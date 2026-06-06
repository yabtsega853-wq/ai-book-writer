"""
BookForge Pro – Bestseller-Grade AI Book Generation Engine
AI:     Groq (primary, if key set) → Pollinations.ai text API (free, no key)
Images: Pollinations.ai image API (free, no key) → Unsplash → Pexels
"""

import os
import json
import uuid
import time
import re
import threading
import requests
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

from flask import Flask, request, jsonify, send_file, render_template, Response
from flask_cors import CORS
from dotenv import load_dotenv

try:
    from groq import Groq
    GROQ_AVAILABLE = True
except ImportError:
    GROQ_AVAILABLE = False

from reportlab.lib.pagesizes import letter
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image,
                                PageBreak, HRFlowable, Table, TableStyle)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib import colors

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

import ebooklib
from ebooklib import epub

load_dotenv()

app = Flask(__name__, static_folder="static", template_folder="templates")
app.secret_key = os.getenv("FLASK_SECRET_KEY", "bookforge_pro_secret")
CORS(app)

BASE_DIR = Path(__file__).parent
BOOKS_DIR = BASE_DIR / "books"
BOOKS_DIR.mkdir(exist_ok=True)

JOBS = {}
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
groq_client = None
GROQ_MODEL = "llama-3.3-70b-versatile"

if GROQ_AVAILABLE and GROQ_API_KEY:
    try:
        groq_client = Groq(api_key=GROQ_API_KEY)
        print("✓ Groq client initialized")
    except Exception as e:
        print(f"⚠ Groq init failed: {e}")

UNSPLASH_KEY = os.getenv("UNSPLASH_KEY")
PEXELS_KEY = os.getenv("PEXELS_KEY")
WORDS_PER_PAGE = 300

# Pollinations endpoints (free, no key required)
POLLINATIONS_IMAGE_URL = "https://image.pollinations.ai/prompt/{prompt}"
POLLINATIONS_TEXT_URL = "https://text.pollinations.ai/openai"

# ===================== UTILITIES =====================


def now_iso():
    return datetime.now(timezone.utc).isoformat()


def emit(job_id, message, level="info", progress=None):
    if job_id and job_id in JOBS:
        JOBS[job_id]["logs"].append(
            {"ts": now_iso(), "level": level, "message": message})
        if progress is not None:
            JOBS[job_id]["progress"] = progress
    print(f"[{job_id[:8] if job_id else 'SYSTEM'}] {message}")

# ===================== IMAGE FETCHING =====================


def fetch_image_pollinations(prompt, width=1280, height=720, model="flux"):
    """
    Generate an image via Pollinations.ai — completely free, no API key needed.
    Returns a URL string that serves the image directly.
    We use the URL form so we can embed it in EPUB too, and download for PDF/DOCX.
    """
    safe_prompt = quote(prompt[:400])  # keep prompt reasonable length
    params = f"width={width}&height={height}&model={model}&nologo=true&enhance=true&private=true"
    return f"https://image.pollinations.ai/prompt/{safe_prompt}?{params}"


def fetch_image(query, orientation="landscape"):
    """
    Image fetch priority:
    1. Pollinations.ai — free AI-generated, always works, no key
    2. Unsplash — real photo (optional key)
    3. Pexels   — real photo (optional key)
    """
    # Always try Pollinations first — it's the most reliable and requires no key
    try:
        w, h = (1280, 720) if orientation == "landscape" else (720, 1024)
        url = fetch_image_pollinations(query, width=w, height=h)
        # Quick HEAD check to see if endpoint is alive
        resp = requests.head(url, timeout=8)
        if resp.status_code < 400:
            return url
    except Exception as e:
        print(f"Pollinations image check failed: {e}")

    # Unsplash fallback
    if UNSPLASH_KEY:
        try:
            resp = requests.get(
                f"https://api.unsplash.com/photos/random?query={quote(query)}"
                f"&orientation={orientation}&client_id={UNSPLASH_KEY}",
                timeout=10
            )
            if resp.ok:
                return resp.json()["urls"]["regular"]
        except:
            pass

    # Pexels fallback
    if PEXELS_KEY:
        try:
            resp = requests.get(
                f"https://api.pexels.com/v1/search?query={quote(query)}&per_page=5&orientation={orientation}",
                headers={"Authorization": PEXELS_KEY}, timeout=10
            )
            if resp.ok and resp.json().get("photos"):
                return resp.json()["photos"][0]["src"]["large"]
        except:
            pass

    # Last resort: return a Pollinations URL anyway (it will generate on load)
    return fetch_image_pollinations(query)


def safe_download_image(url, dest_path):
    """
    Download image to disk. For Pollinations URLs the server generates
    the image server-side and streams it — allow a longer timeout.
    """
    try:
        timeout = 60 if "pollinations.ai" in url else 15
        r = requests.get(url, timeout=timeout, stream=True)
        if r.status_code == 200 and len(r.content) > 1024:  # sanity: >1KB
            with open(dest_path, 'wb') as f:
                for chunk in r.iter_content(8192):
                    f.write(chunk)
            return True
    except Exception as e:
        print(f"Image download error ({url[:60]}...): {e}")
    return False

# ===================== POLLINATIONS TEXT API =====================


def call_pollinations_text(messages, temperature=0.8, max_tokens=4000, model="openai"):
    """
    Call Pollinations free text API (OpenAI-compatible endpoint).
    No API key required. Falls back cleanly on error.
    """
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
        "private": True,
        "seed": int(time.time()) % 999999  # slight variation each call
    }
    try:
        resp = requests.post(
            POLLINATIONS_TEXT_URL,
            json=payload,
            timeout=120,
            headers={"Content-Type": "application/json"}
        )
        if resp.ok:
            data = resp.json()
            return data["choices"][0]["message"]["content"]
        else:
            print(
                f"Pollinations text error {resp.status_code}: {resp.text[:200]}")
    except Exception as e:
        print(f"Pollinations text exception: {e}")
    return None


def ai_complete(messages, temperature=0.8, max_tokens=4000):
    """
    Unified AI completion:
    1. Groq (fast, high quality) — if API key set and client ready
    2. Pollinations text API    — free, no key, slightly slower
    3. None                     — caller uses fallback template
    """
    # Try Groq first
    if groq_client:
        try:
            response = groq_client.chat.completions.create(
                model=GROQ_MODEL,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens
            )
            return response.choices[0].message.content
        except Exception as e:
            err = str(e).lower()
            if "rate" in err or "limit" in err or "quota" in err:
                print(
                    f"Groq rate limit hit — falling back to Pollinations: {e}")
            else:
                print(f"Groq error — falling back to Pollinations: {e}")

    # Pollinations fallback (always free)
    result = call_pollinations_text(
        messages, temperature=temperature, max_tokens=max_tokens)
    if result:
        return result

    return None  # Both failed → caller uses template fallback

# ===================== PROMPTS - BESTSELLER CALIBER =====================


GENRE_PROFILES = {
    "self-help": {
        "tone": "authoritative yet warm, like a trusted mentor",
        "structure": "transformation arc: problem → insight → action → results",
        "hooks": "personal stories, research citations, powerful statistics",
        "style": "Malcolm Gladwell meets Tony Robbins — narrative-driven with actionable frameworks"
    },
    "business": {
        "tone": "confident, data-driven, executive-level",
        "structure": "concept → framework → case study → application → metrics",
        "hooks": "billion-dollar company examples, counterintuitive insights, proprietary frameworks",
        "style": "McKinsey clarity meets Seth Godin's provocative voice"
    },
    "fiction": {
        "tone": "immersive, emotionally resonant, cinematic",
        "structure": "inciting incident → rising tension → midpoint shift → crisis → climax → resolution",
        "hooks": "in medias res opening, flawed protagonist, unexpected plot turns",
        "style": "Stephen King's pacing meets Donna Tartt's literary depth"
    },
    "memoir": {
        "tone": "honest, vulnerable, reflective with earned wisdom",
        "structure": "present moment → past exploration → revelation → transformation",
        "hooks": "brutal honesty, universal themes in personal experience, redemption arc",
        "style": "Tara Westover's unflinching clarity meets Michelle Obama's warmth"
    },
    "science": {
        "tone": "curious, accessible, intellectually exciting",
        "structure": "mystery → investigation → discovery → implications → future",
        "hooks": "mind-bending facts, expert interviews, paradigm-shifting ideas",
        "style": "Carl Sagan's wonder meets Neil deGrasse Tyson's accessibility"
    },
    "history": {
        "tone": "authoritative, narrative-rich, connecting past to present",
        "structure": "scene-setting → context → key actors → turning points → legacy",
        "hooks": "untold stories, revisionist angles, vivid scene reconstruction",
        "style": "Simon Schama's narrative sweep meets Yuval Noah Harari's big ideas"
    },
    "thriller": {
        "tone": "tense, fast-paced, addictively readable",
        "structure": "hook → escalation → twist → reversal → explosive climax",
        "hooks": "chapter-ending cliffhangers, unreliable narrators, ticking clock",
        "style": "Lee Child's propulsive momentum meets Gillian Flynn's psychological depth"
    },
    "romance": {
        "tone": "emotionally charged, sensory-rich, deeply character-driven",
        "structure": "meet → attraction → conflict → separation → reunion → HEA",
        "hooks": "electric chemistry, emotional vulnerability, swoon-worthy moments",
        "style": "Nora Roberts' warmth meets Sally Rooney's modern psychological realism"
    }
}


def get_genre_profile(genre):
    genre_lower = genre.lower()
    for key in GENRE_PROFILES:
        if key in genre_lower:
            return GENRE_PROFILES[key]
    return GENRE_PROFILES["self-help"]

# ===================== BOOK STRUCTURE GENERATION =====================


def generate_book_structure(job_id, title, genre, target_pages, author_name="", description=""):
    emit(job_id, "📚 Crafting bestseller-caliber book architecture...", progress=8)

    profile = get_genre_profile(genre)
    total_words = target_pages * WORDS_PER_PAGE
    num_chapters = max(7, min(30, target_pages // 8))
    words_per_chapter = total_words // num_chapters

    prompt = f"""You are a senior literary editor and bestselling author coach at a top-5 publishing house. 
Your books have appeared on the New York Times Bestseller list. You understand what makes readers UNABLE to put a book down.

Create a complete, commercial-grade book architecture for:
Title: "{title}"
Genre: {genre}
Author: {author_name or "The Author"}
Description/Vision: {description or "Create the most compelling version of this concept"}
Target: {target_pages} pages (~{total_words:,} words)
Chapters: {num_chapters}

Genre Profile:
- Tone: {profile['tone']}
- Structure: {profile['structure']}
- Hooks: {profile['hooks']}
- Style: {profile['style']}

Requirements for a BESTSELLER:
1. Opening hook that creates immediate tension or curiosity
2. Each chapter title must be provocative, memorable, and make readers NEED to know more
3. Build narrative momentum — each chapter must end with a thread that pulls into the next
4. Include a transformational arc for the reader
5. Weave in emotional beats alongside informational/plot beats
6. Front matter that sells the book before chapter 1 even begins

Return ONLY valid JSON (no markdown, no preamble):
{{
  "title": "{title}",
  "subtitle": "A powerful, intriguing subtitle (8-12 words)",
  "tagline": "One-sentence marketing hook (under 20 words)",
  "genre": "{genre}",
  "target_audience": "Specific description of ideal reader",
  "core_promise": "What transformation/experience this book delivers",
  "opening_hook": "2-3 sentence powerful opening for the book",
  "chapters": [
    {{
      "number": 1,
      "title": "Provocative, irresistible chapter title",
      "hook": "Opening hook sentence for this chapter",
      "summary": "What this chapter does for the reader (2-3 sentences)",
      "key_points": ["specific insight 1", "specific insight 2", "specific insight 3", "specific insight 4"],
      "emotional_beat": "The emotional journey of this chapter",
      "chapter_end_hook": "Cliffhanger or compelling thread that pulls to next chapter",
      "image_prompt": "Specific, evocative image that captures this chapter's essence",
      "estimated_words": {words_per_chapter}
    }}
  ],
  "conclusion_summary": "What the conclusion achieves for the reader",
  "about_author": "Compelling 3-sentence author bio",
  "back_cover_copy": "60-word marketing copy for the back cover"
}}"""

    content = ai_complete(
        [{"role": "user", "content": prompt}],
        temperature=0.75,
        max_tokens=6000
    )
    if content:
        try:
            json_match = re.search(r'\{.*\}', content, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group())
                emit(
                    job_id, f"✅ Architecture ready: {len(data['chapters'])} chapters planned", progress=15)
                return data
        except Exception as e:
            emit(job_id, f"Structure parse error: {e}", level="warn")
    else:
        emit(job_id, "⚡ AI unavailable — using template structure", level="warn")

    return generate_book_structure_fallback(title, genre, target_pages)


def generate_book_structure_fallback(title, genre, target_pages):
    num_chapters = max(7, min(25, target_pages // 8))
    words_per_chapter = (target_pages * WORDS_PER_PAGE) // num_chapters
    return {
        "title": title,
        "subtitle": f"A Transformative Guide to Mastering {title}",
        "tagline": f"Everything you need to know about {title}",
        "genre": genre,
        "target_audience": "Motivated readers seeking real transformation",
        "core_promise": f"Complete mastery of {title}",
        "opening_hook": f"What if everything you thought you knew about {title} was wrong? This book changes everything.",
        "chapters": [
            {
                "number": i+1,
                "title": f"Chapter {i+1}: The {['Hidden', 'Secret', 'Essential', 'Critical', 'Transformative', 'Revolutionary', 'Ultimate'][i % 7]} Truth About {title.split()[0]}",
                "hook": f"No one told you this, but it changes everything.",
                "summary": f"Chapter {i+1} reveals essential insights that will transform your understanding of {title}.",
                "key_points": [f"Key insight {j+1}" for j in range(4)],
                "emotional_beat": "Revelation and empowerment",
                "chapter_end_hook": "But the real question is what comes next...",
                "image_prompt": f"{title} concept visualization",
                "estimated_words": words_per_chapter
            } for i in range(num_chapters)
        ],
        "conclusion_summary": "Synthesizes the transformation journey with clear next steps",
        "about_author": "A passionate expert dedicated to sharing transformative knowledge with the world.",
        "back_cover_copy": f"This groundbreaking book on {title} will change how you see the world. Essential reading."
    }

# ===================== CHAPTER CONTENT GENERATION =====================


def generate_chapter_content(job_id, chapter, book_title, genre, book_structure, chapter_index, total_chapters):
    progress = 20 + int(55 * chapter_index / total_chapters)
    emit(
        job_id, f"✍️  Writing Chapter {chapter['number']}: {chapter['title']}...", progress=progress)

    profile = get_genre_profile(genre)
    all_chapters = book_structure.get('chapters', [])
    prev_chapter = all_chapters[chapter_index -
                                1] if chapter_index > 0 else None
    next_chapter = all_chapters[chapter_index +
                                1] if chapter_index < len(all_chapters) - 1 else None

    prompt = f"""You are a New York Times bestselling author writing Chapter {chapter['number']} of "{book_title}".

BOOK CONTEXT:
- Genre: {genre}
- Core Promise: {book_structure.get('core_promise', '')}
- Writing Style: {profile['style']}
- Tone: {profile['tone']}

THIS CHAPTER:
- Title: {chapter['title']}
- Opening Hook: {chapter.get('hook', '')}
- Chapter Summary: {chapter['summary']}
- Key Points: {', '.join(chapter['key_points'])}
- Emotional Beat: {chapter.get('emotional_beat', '')}
- End Hook: {chapter.get('chapter_end_hook', '')}

CONTINUITY:
{f"Previous chapter was about: {prev_chapter['summary']}" if prev_chapter else "This is the opening chapter — establish the world and hook immediately"}
{f"Next chapter covers: {next_chapter['summary']}" if next_chapter else "This is the final chapter before conclusion — bring it home"}

CRAFT REQUIREMENTS (this is what separates a bestseller from everything else):
1. OPEN with the hook sentence provided — make it unforgettable
2. Use the "show don't tell" principle throughout
3. Include at least ONE vivid story, case study, or scene that illustrates the main point
4. Build in TWO subheading sections using **Subheading** format
5. Include one surprising statistic, research finding, or counterintuitive insight
6. Create emotional resonance — the reader should FEEL something
7. End with the chapter_end_hook to create irresistible pull to continue reading
8. Target: {chapter['estimated_words']} words — be thorough, not padded

Write the complete chapter now. Start directly with the content — no chapter title, just the prose:"""

    content = ai_complete(
        [{"role": "user", "content": prompt}],
        temperature=0.82,
        max_tokens=4000
    )
    if content:
        return content

    emit(
        job_id, f"⚡ Chapter {chapter['number']}: using template (AI unavailable)", level="warn")
    return generate_chapter_content_fallback(chapter, book_title)


def generate_chapter_content_fallback(chapter, book_title):
    content = f"""{chapter.get('hook', f"Here is what you need to know about {chapter['title']}.")}

This chapter explores the essential dimensions of {chapter['title'].lower()} in the context of {book_title}. 
{chapter['summary']}

**The Core Insight**

Every meaningful change begins with understanding the fundamental principles at work. What we discover here challenges conventional wisdom and opens new pathways to transformation.

The research is clear: people who master these concepts consistently outperform those who don't by a significant margin. But knowing isn't enough — application is everything.

**Putting It Into Practice**

The gap between knowing and doing is where most people get stuck. Here's how to bridge it:

First, acknowledge where you currently stand. Honest self-assessment is the prerequisite to any genuine progress. Second, identify the single most important lever — the one change that creates cascading positive effects. Third, implement with consistency before optimizing.

Key principles to internalize:
- Mastery compounds over time, but only if you start today
- Small consistent actions outperform sporadic heroic efforts
- Your environment shapes your behavior more than willpower ever will
- Measure what matters, ignore what doesn't

**Moving Forward**

As you internalize these insights, remember that {chapter['summary'].lower()}

{chapter.get('chapter_end_hook', 'The next chapter reveals something that will fundamentally change your approach...')}
"""
    return content

# ===================== INTRODUCTION & CONCLUSION =====================


def generate_introduction(job_id, book_structure, genre):
    emit(job_id, "📖 Writing gripping introduction...", progress=17)

    profile = get_genre_profile(genre)
    prompt = f"""Write a gripping introduction for the book "{book_structure['title']}".

Subtitle: {book_structure.get('subtitle', '')}
Core Promise: {book_structure.get('core_promise', '')}
Target Reader: {book_structure.get('target_audience', '')}
Style: {profile['style']}

Opening Hook: {book_structure.get('opening_hook', '')}

The introduction must:
1. Open with the provided hook — make the first sentence undeniable
2. Establish the author's authority and empathy ("I've been where you are")
3. Paint the reader's current pain or desire so precisely they feel seen
4. Make an irresistible promise — what they'll have/know/be able to do by the end
5. Give a compelling road map of the journey ahead
6. End with an invitation that makes them DESPERATE to start Chapter 1
Target: 600-800 words. Write with conviction and genuine warmth."""

    content = ai_complete(
        [{"role": "user", "content": prompt}],
        temperature=0.78,
        max_tokens=1500
    )
    if content:
        return content
    return f"Welcome to {book_structure['title']}. {book_structure.get('opening_hook', 'This book will change how you see the world.')}"


def generate_conclusion(job_id, book_structure, genre):
    emit(job_id, "🎯 Writing powerful conclusion...", progress=82)

    chapters_journey = "\n".join([
        f"Chapter {c['number']}: {c['title']} — {c.get('emotional_beat', c['summary'])}"
        for c in book_structure['chapters']
    ])
    prompt = f"""Write a powerful, emotionally resonant conclusion for "{book_structure['title']}".

The reader's journey through the chapters:
{chapters_journey}

The conclusion must:
1. Open by honoring how far the reader has come — acknowledge their transformation
2. Synthesize the 3-5 most important insights (not a boring summary — a crystallization)
3. Address the "what now?" question with specific, actionable next steps
4. Create a "graduation moment" — the reader feels genuinely changed
5. End with a memorable closing statement they'll quote and remember
Target: 600-800 words. This is the last thing they read — make it matter."""

    content = ai_complete(
        [{"role": "user", "content": prompt}],
        temperature=0.78,
        max_tokens=1500
    )
    if content:
        return content
    return generate_conclusion_fallback(book_structure['title'])


def generate_conclusion_fallback(book_title):
    return f"""You've reached the end of {book_title}, but this is really just the beginning.

**The Transformation Is Real**

What you've absorbed across these pages isn't just information — it's a new lens through which to see your challenges, your opportunities, and your potential. The insights here don't expire. They compound.

**Your Next Steps**

The difference between people who change their lives with books and those who don't comes down to one thing: implementation. Here's your three-step launch:

First, identify your single most important insight from this book. Write it down right now. Second, commit to one concrete action you'll take in the next 24 hours based on that insight. Third, schedule a review in 30 days to assess your progress.

**A Final Word**

The world needs what only you can bring. This book was written to help you become more fully yourself, more capable, more purposeful. The knowledge is yours now. Use it boldly.

Go create something extraordinary."""

# ===================== PDF GENERATION - PROFESSIONAL =====================


def generate_pdf(book_data, output_path):
    doc = SimpleDocTemplate(
        str(output_path), pagesize=letter,
        rightMargin=80, leftMargin=80,
        topMargin=90, bottomMargin=80
    )
    styles = getSampleStyleSheet()

    # Professional color palette
    ink = colors.HexColor('#1a1a2e')
    accent = colors.HexColor('#e94560')
    subtle = colors.HexColor('#6c757d')
    light_bg = colors.HexColor('#f8f9fa')

    title_style = ParagraphStyle('BookTitle', parent=styles['Normal'],
                                 fontSize=36, fontName='Helvetica-Bold', alignment=TA_CENTER,
                                 textColor=ink, spaceAfter=16, leading=42)
    subtitle_style = ParagraphStyle('Subtitle', parent=styles['Normal'],
                                    fontSize=16, fontName='Helvetica', alignment=TA_CENTER,
                                    textColor=subtle, spaceAfter=8, leading=20)
    tagline_style = ParagraphStyle('Tagline', parent=styles['Normal'],
                                   fontSize=13, fontName='Helvetica-Oblique', alignment=TA_CENTER,
                                   textColor=accent, spaceAfter=0, leading=18)
    chapter_title_style = ParagraphStyle('ChapterTitle', parent=styles['Normal'],
                                         fontSize=24, fontName='Helvetica-Bold', alignment=TA_LEFT,
                                         textColor=ink, spaceBefore=0, spaceAfter=8, leading=30)
    chapter_label_style = ParagraphStyle('ChapterLabel', parent=styles['Normal'],
                                         fontSize=11, fontName='Helvetica', alignment=TA_LEFT,
                                         textColor=accent, spaceBefore=0, spaceAfter=4, leading=14)
    heading2_style = ParagraphStyle('H2', parent=styles['Normal'],
                                    fontSize=14, fontName='Helvetica-Bold', alignment=TA_LEFT,
                                    textColor=ink, spaceBefore=18, spaceAfter=8, leading=18)
    body_style = ParagraphStyle('Body', parent=styles['Normal'],
                                fontSize=11, fontName='Helvetica', alignment=TA_JUSTIFY,
                                textColor=colors.HexColor('#2d3436'), spaceAfter=10, leading=18)
    hook_style = ParagraphStyle('Hook', parent=styles['Normal'],
                                fontSize=13, fontName='Helvetica-Oblique', alignment=TA_JUSTIFY,
                                textColor=colors.HexColor('#2d3436'), spaceBefore=0, spaceAfter=16, leading=20,
                                leftIndent=20, rightIndent=20, borderColor=accent, borderWidth=2, borderPadding=12)
    toc_title_style = ParagraphStyle('TocTitle', parent=styles['Normal'],
                                     fontSize=22, fontName='Helvetica-Bold', alignment=TA_LEFT,
                                     textColor=ink, spaceAfter=24, leading=28)
    toc_item_style = ParagraphStyle('TocItem', parent=styles['Normal'],
                                    fontSize=11, fontName='Helvetica', alignment=TA_LEFT,
                                    textColor=colors.HexColor('#2d3436'), spaceAfter=6, leading=16)
    toc_sub_style = ParagraphStyle('TocSub', parent=styles['Normal'],
                                   fontSize=10, fontName='Helvetica-Oblique', alignment=TA_LEFT,
                                   textColor=subtle, spaceAfter=10, leading=14, leftIndent=20)
    promo_style = ParagraphStyle('Promo', parent=styles['Normal'],
                                 fontSize=12, fontName='Helvetica-Oblique', alignment=TA_JUSTIFY,
                                 textColor=colors.HexColor('#2d3436'), spaceAfter=12, leading=18,
                                 leftIndent=20, rightIndent=20)

    story = []

    # ── TITLE PAGE ──
    story.append(Spacer(1, 60))
    story.append(Paragraph(book_data['title'], title_style))
    story.append(Spacer(1, 12))
    if book_data.get('subtitle'):
        story.append(Paragraph(book_data['subtitle'], subtitle_style))
    story.append(Spacer(1, 8))
    if book_data.get('tagline'):
        story.append(Paragraph(f'"{book_data["tagline"]}"', tagline_style))
    story.append(Spacer(1, 30))
    story.append(HRFlowable(width="60%", thickness=2,
                 color=accent, spaceAfter=30, hAlign='CENTER'))
    story.append(Spacer(1, 20))
    if book_data.get('back_cover_copy'):
        story.append(Paragraph(book_data['back_cover_copy'], promo_style))
    story.append(Spacer(1, 40))
    story.append(Paragraph(f"Genre: {book_data['genre']}", subtitle_style))
    story.append(Spacer(1, 20))
    if book_data.get('about_author'):
        story.append(HRFlowable(width="40%", thickness=1,
                     color=subtle, spaceAfter=16, hAlign='CENTER'))
        story.append(Paragraph(book_data['about_author'], subtitle_style))
    story.append(PageBreak())

    # ── TABLE OF CONTENTS ──
    story.append(Spacer(1, 20))
    story.append(Paragraph("Table of Contents", toc_title_style))
    story.append(HRFlowable(width="100%", thickness=1,
                 color=colors.HexColor('#dee2e6'), spaceAfter=20))
    story.append(Spacer(1, 8))
    story.append(Paragraph("Introduction", toc_item_style))
    story.append(Spacer(1, 8))
    for ch in book_data['chapters']:
        story.append(
            Paragraph(f"<b>Chapter {ch['number']}:</b> {ch['title']}", toc_item_style))
        if ch.get('summary'):
            brief = ch['summary'][:80] + \
                '...' if len(ch['summary']) > 80 else ch['summary']
            story.append(Paragraph(brief, toc_sub_style))
    story.append(Spacer(1, 8))
    story.append(Paragraph("Conclusion", toc_item_style))
    story.append(PageBreak())

    # ── INTRODUCTION ──
    story.append(Spacer(1, 20))
    story.append(Paragraph("INTRODUCTION", chapter_label_style))
    story.append(Paragraph("Before We Begin", chapter_title_style))
    story.append(HRFlowable(width="100%", thickness=1,
                 color=colors.HexColor('#dee2e6'), spaceAfter=16))
    story.append(Spacer(1, 8))
    if book_data.get('introduction'):
        for line in book_data['introduction'].split('\n'):
            if line.strip().startswith('**') and line.strip().endswith('**'):
                story.append(Paragraph(line.strip(
                    '*').strip(), heading2_style))
            elif line.strip():
                story.append(Paragraph(line.strip(), body_style))
    story.append(PageBreak())

    # ── CHAPTERS ──
    for ch in book_data['chapters']:
        story.append(Spacer(1, 20))
        story.append(Paragraph(f"CHAPTER {ch['number']}", chapter_label_style))
        story.append(Paragraph(ch['title'], chapter_title_style))
        story.append(HRFlowable(width="100%", thickness=1,
                     color=colors.HexColor('#dee2e6'), spaceAfter=16))
        story.append(Spacer(1, 8))

        # Chapter image
        if ch.get('image_local_path') and Path(ch['image_local_path']).exists():
            try:
                img = Image(ch['image_local_path'],
                            width=4.5*inch, height=3*inch)
                img.hAlign = 'CENTER'
                story.append(img)
                story.append(Spacer(1, 16))
            except Exception as e:
                print(f"Image error ch{ch['number']}: {e}")

        # Content
        lines = ch['content'].split('\n')
        for i, line in enumerate(lines):
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith('**') and stripped.endswith('**'):
                story.append(Paragraph(stripped.strip(
                    '*').strip(), heading2_style))
            elif stripped.startswith('**') and stripped.count('**') >= 2:
                story.append(
                    Paragraph(stripped.replace('**', ''), heading2_style))
            elif i == 0 and len(stripped) < 200:
                story.append(Paragraph(stripped, hook_style))
            else:
                story.append(Paragraph(stripped, body_style))

        story.append(PageBreak())

    # ── CONCLUSION ──
    story.append(Spacer(1, 20))
    story.append(Paragraph("CONCLUSION", chapter_label_style))
    story.append(Paragraph("The Journey Forward", chapter_title_style))
    story.append(HRFlowable(width="100%", thickness=1,
                 color=colors.HexColor('#dee2e6'), spaceAfter=16))
    story.append(Spacer(1, 8))
    for line in book_data['conclusion'].split('\n'):
        if line.strip().startswith('**') and line.strip().endswith('**'):
            story.append(Paragraph(line.strip('*').strip(), heading2_style))
        elif line.strip():
            story.append(Paragraph(line.strip(), body_style))
    story.append(PageBreak())

    # ── ABOUT THE AUTHOR ──
    story.append(Spacer(1, 60))
    story.append(Paragraph("About the Author", toc_title_style))
    story.append(HRFlowable(width="40%", thickness=2,
                 color=accent, spaceAfter=24))
    if book_data.get('about_author'):
        story.append(Paragraph(book_data['about_author'], body_style))

    doc.build(story)
    return output_path

# ===================== DOCX GENERATION - PROFESSIONAL =====================


def generate_docx(book_data, output_path):
    doc = Document()

    # Document settings
    sections = doc.sections
    for section in sections:
        section.top_margin = Inches(1.2)
        section.bottom_margin = Inches(1.0)
        section.left_margin = Inches(1.2)
        section.right_margin = Inches(1.2)

    def add_heading_styled(text, level, color_hex='1a1a2e', size=None):
        h = doc.add_heading(text, level=level)
        h.alignment = WD_ALIGN_PARAGRAPH.LEFT
        for run in h.runs:
            run.font.color.rgb = RGBColor.from_string(color_hex)
            if size:
                run.font.size = Pt(size)
        return h

    def add_styled_paragraph(text, size=11, italic=False, color='2d3436', space_after=8):
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(space_after)
        p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        run = p.add_run(text)
        run.font.size = Pt(size)
        run.font.italic = italic
        run.font.color.rgb = RGBColor.from_string(color)
        return p

    # Title Page
    doc.add_paragraph()
    t = doc.add_heading(book_data['title'], 0)
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if book_data.get('subtitle'):
        sub = doc.add_paragraph(book_data['subtitle'])
        sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if book_data.get('tagline'):
        tl = doc.add_paragraph(f'"{book_data["tagline"]}"')
        tl.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for run in tl.runs:
            run.font.italic = True
            run.font.color.rgb = RGBColor.from_string('e94560')
    doc.add_paragraph()
    if book_data.get('back_cover_copy'):
        bc = doc.add_paragraph(book_data['back_cover_copy'])
        bc.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_page_break()

    # TOC
    add_heading_styled("Table of Contents", 1, size=22)
    doc.add_paragraph()
    doc.add_paragraph("Introduction")
    for ch in book_data['chapters']:
        p = doc.add_paragraph(f"Chapter {ch['number']}: {ch['title']}")
        p.runs[0].font.bold = True
    doc.add_paragraph("Conclusion")
    doc.add_page_break()

    # Introduction
    add_heading_styled("Introduction", 1, color='e94560', size=14)
    add_heading_styled("Before We Begin", 2, size=20)
    if book_data.get('introduction'):
        for line in book_data['introduction'].split('\n'):
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith('**') and stripped.endswith('**'):
                add_heading_styled(stripped.strip('*').strip(), 3, size=14)
            else:
                add_styled_paragraph(stripped)
    doc.add_page_break()

    # Chapters
    for ch in book_data['chapters']:
        label = doc.add_paragraph(f"CHAPTER {ch['number']}")
        for run in label.runs:
            run.font.color.rgb = RGBColor.from_string('e94560')
            run.font.size = Pt(11)
        add_heading_styled(ch['title'], 2, size=22)
        if ch.get('image_local_path') and Path(ch['image_local_path']).exists():
            try:
                doc.add_picture(ch['image_local_path'], width=Inches(5))
            except:
                pass
        for line in ch['content'].split('\n'):
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith('**') and stripped.endswith('**'):
                add_heading_styled(stripped.strip('*').strip(), 3, size=14)
            else:
                add_styled_paragraph(stripped)
        doc.add_page_break()

    # Conclusion
    label = doc.add_paragraph("CONCLUSION")
    for run in label.runs:
        run.font.color.rgb = RGBColor.from_string('e94560')
        run.font.size = Pt(11)
    add_heading_styled("The Journey Forward", 2, size=22)
    for line in book_data['conclusion'].split('\n'):
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith('**') and stripped.endswith('**'):
            add_heading_styled(stripped.strip('*').strip(), 3, size=14)
        else:
            add_styled_paragraph(stripped)
    doc.add_page_break()

    # About Author
    add_heading_styled("About the Author", 1, size=20)
    if book_data.get('about_author'):
        add_styled_paragraph(book_data['about_author'], size=12)

    doc.save(str(output_path))
    return output_path

# ===================== EPUB GENERATION =====================


def generate_epub(book_data, output_path):
    book = epub.EpubBook()
    book.set_identifier(str(uuid.uuid4()))
    book.set_title(book_data['title'])
    book.set_language('en')
    book.add_author(book_data.get('about_author', 'AI Book Writer')[:50])

    css_content = """
body { font-family: Georgia, serif; margin: 2em 3em; line-height: 1.7; color: #2d3436; }
h1 { font-size: 2em; color: #1a1a2e; margin-bottom: 0.5em; border-bottom: 2px solid #e94560; padding-bottom: 0.3em; }
h2 { font-size: 1.4em; color: #1a1a2e; margin-top: 1.5em; }
h3 { font-size: 1.15em; color: #1a1a2e; margin-top: 1.2em; }
p { margin-bottom: 1em; text-align: justify; }
.chapter-label { color: #e94560; font-size: 0.85em; letter-spacing: 0.1em; text-transform: uppercase; font-family: sans-serif; }
.tagline { color: #e94560; font-style: italic; font-size: 1.1em; }
.hook { border-left: 3px solid #e94560; padding-left: 1em; font-style: italic; margin: 1.5em 0; }
img { max-width: 100%; height: auto; margin: 1em 0; }
"""
    css = epub.EpubItem(uid="style", file_name="style.css",
                        media_type="text/css", content=css_content)
    book.add_item(css)

    spine_items = []

    # Title page
    tp = epub.EpubHtml(title='Title Page',
                       file_name='title_page.xhtml', lang='en')
    tp.add_link(href='style.css', rel='stylesheet', type='text/css')
    tp.content = f"""<h1>{book_data['title']}</h1>
<p><em>{book_data.get('subtitle', '')}</em></p>
<p class="tagline">"{book_data.get('tagline', '')}"</p>
<p>{book_data.get('back_cover_copy', '')}</p>"""
    book.add_item(tp)
    spine_items.append(tp)

    # Introduction
    intro = epub.EpubHtml(title='Introduction',
                          file_name='intro.xhtml', lang='en')
    intro.add_link(href='style.css', rel='stylesheet', type='text/css')
    intro_html = '<p class="chapter-label">Introduction</p><h1>Before We Begin</h1>'
    for line in book_data.get('introduction', '').split('\n'):
        s = line.strip()
        if not s:
            continue
        if s.startswith('**') and s.endswith('**'):
            intro_html += f'<h2>{s.strip("*").strip()}</h2>'
        else:
            intro_html += f'<p>{s}</p>'
    intro.content = intro_html
    book.add_item(intro)
    spine_items.append(intro)

    # Chapters
    for ch in book_data['chapters']:
        chap = epub.EpubHtml(
            title=ch['title'], file_name=f'chap_{ch["number"]}.xhtml', lang='en')
        chap.add_link(href='style.css', rel='stylesheet', type='text/css')
        html = f'<p class="chapter-label">Chapter {ch["number"]}</p><h1>{ch["title"]}</h1>'
        if ch.get('image_url'):
            html += f'<img src="{ch["image_url"]}" alt="{ch["title"]}" />'
        lines = ch['content'].split('\n')
        for i, line in enumerate(lines):
            s = line.strip()
            if not s:
                continue
            if s.startswith('**') and s.endswith('**'):
                html += f'<h2>{s.strip("*").strip()}</h2>'
            elif i == 0:
                html += f'<p class="hook">{s}</p>'
            else:
                html += f'<p>{s}</p>'
        chap.content = html
        book.add_item(chap)
        spine_items.append(chap)

    # Conclusion
    conc = epub.EpubHtml(title='Conclusion',
                         file_name='conclusion.xhtml', lang='en')
    conc.add_link(href='style.css', rel='stylesheet', type='text/css')
    conc_html = '<p class="chapter-label">Conclusion</p><h1>The Journey Forward</h1>'
    for line in book_data['conclusion'].split('\n'):
        s = line.strip()
        if not s:
            continue
        if s.startswith('**') and s.endswith('**'):
            conc_html += f'<h2>{s.strip("*").strip()}</h2>'
        else:
            conc_html += f'<p>{s}</p>'
    conc.content = conc_html
    book.add_item(conc)
    spine_items.append(conc)

    # About Author
    about = epub.EpubHtml(title='About the Author',
                          file_name='author.xhtml', lang='en')
    about.add_link(href='style.css', rel='stylesheet', type='text/css')
    about.content = f'<h1>About the Author</h1><p>{book_data.get("about_author", "")}</p>'
    book.add_item(about)
    spine_items.append(about)

    book.spine = ['nav'] + spine_items
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    epub.write_epub(str(output_path), book, {})
    return output_path

# ===================== MAIN JOB RUNNER =====================


def run_book_job(job_id, params):
    job = JOBS[job_id]
    job["status"] = "running"
    job["started_at"] = now_iso()

    try:
        title = params["title"]
        genre = params.get("genre", "Self-Help")
        target_pages = int(params.get("pages", 150))
        auto_images = params.get("auto_images", True)
        author_name = params.get("author_name", "")
        description = params.get("description", "")

        ai_source = "Groq" if groq_client else "Pollinations.ai"
        emit(
            job_id, f"🚀 BookForge Pro: Generating '{title}' ({target_pages} pages) via {ai_source}", progress=3)

        # Step 1: Architecture
        structure = generate_book_structure(
            job_id, title, genre, target_pages, author_name, description)
        emit(
            job_id, f"📐 Blueprint: {len(structure['chapters'])} chapters planned", progress=16)

        # Step 2: Introduction
        introduction = generate_introduction(job_id, structure, genre)
        emit(job_id, "✅ Introduction complete", progress=19)

        # Step 3: Chapters
        chapters_with_content = []
        total = len(structure['chapters'])
        for idx, ch in enumerate(structure['chapters']):
            content = generate_chapter_content(
                job_id, ch, title, genre, structure, idx, total)

            image_local_path = None
            image_url = None
            if auto_images:
                query = ch.get('image_prompt', f"{title} {ch['title']}")
                image_url = fetch_image(query, "landscape")
                if image_url:
                    img_filename = f"img_{job_id}_{idx}.jpg"
                    img_path = BOOKS_DIR / img_filename
                    if safe_download_image(image_url, img_path):
                        image_local_path = str(img_path)
                    else:
                        image_url = None

            chapters_with_content.append({
                **ch,
                "content": content,
                "image_url": image_url,
                "image_local_path": image_local_path
            })
            emit(job_id, f"✅ Chapter {ch['number']} complete: {ch['title'][:50]}",
                 progress=20 + int(60 * (idx + 1) / total))

        # Step 4: Conclusion
        conclusion = generate_conclusion(job_id, structure, genre)
        emit(job_id, "✅ Conclusion complete", progress=84)

        book_data = {
            "title": structure.get("title", title),
            "subtitle": structure.get("subtitle", ""),
            "tagline": structure.get("tagline", ""),
            "genre": genre,
            "target_audience": structure.get("target_audience", ""),
            "core_promise": structure.get("core_promise", ""),
            "chapters": chapters_with_content,
            "introduction": introduction,
            "conclusion": conclusion,
            "about_author": structure.get("about_author", "Generated by BookForge Pro"),
            "back_cover_copy": structure.get("back_cover_copy", "")
        }

        # Step 5: Export files
        emit(job_id, "📄 Rendering professional PDF...", progress=87)
        pdf_path = BOOKS_DIR / f"{job_id}.pdf"
        generate_pdf(book_data, pdf_path)
        emit(job_id, "✅ PDF complete", progress=91)

        emit(job_id, "📝 Rendering DOCX...", progress=92)
        docx_path = BOOKS_DIR / f"{job_id}.docx"
        generate_docx(book_data, docx_path)
        emit(job_id, "✅ DOCX complete", progress=95)

        emit(job_id, "📱 Rendering EPUB...", progress=96)
        epub_path = BOOKS_DIR / f"{job_id}.epub"
        generate_epub(book_data, epub_path)
        emit(job_id, "✅ EPUB complete", progress=98)

        # Cleanup temp images
        for ch in chapters_with_content:
            if ch.get('image_local_path') and Path(ch['image_local_path']).exists():
                try:
                    os.unlink(ch['image_local_path'])
                except:
                    pass

        # Store preview data
        preview = {
            "title": book_data["title"],
            "subtitle": book_data["subtitle"],
            "tagline": book_data["tagline"],
            "genre": genre,
            "target_audience": book_data["target_audience"],
            "core_promise": book_data["core_promise"],
            "back_cover_copy": book_data["back_cover_copy"],
            "about_author": book_data["about_author"],
            "chapters": [{"number": c["number"], "title": c["title"], "summary": c["summary"],
                          "hook": c.get("hook", ""), "key_points": c["key_points"]}
                         for c in chapters_with_content],
            "introduction_preview": introduction[:500] + "..." if len(introduction) > 500 else introduction,
            "conclusion_preview": conclusion[:500] + "..." if len(conclusion) > 500 else conclusion,
            "chapter_previews": {c["number"]: c["content"][:400] + "..." for c in chapters_with_content}
        }

        job["status"] = "complete"
        job["progress"] = 100
        job["pdf_path"] = str(pdf_path)
        job["docx_path"] = str(docx_path)
        job["epub_path"] = str(epub_path)
        job["title"] = book_data["title"]
        job["subtitle"] = book_data["subtitle"]
        job["pages"] = target_pages
        job["chapter_count"] = len(chapters_with_content)
        job["word_count"] = target_pages * WORDS_PER_PAGE
        job["completed_at"] = now_iso()
        job["preview"] = preview

        total_chapters = len(chapters_with_content)
        emit(job_id,
             f"🎉 '{book_data['title']}' is ready! {total_chapters} chapters · ~{target_pages * WORDS_PER_PAGE:,} words · 3 formats",
             level="success", progress=100)

    except Exception as e:
        job["status"] = "error"
        job["error"] = str(e)
        emit(job_id, f"Fatal error: {e}", level="error")
        import traceback
        traceback.print_exc()

# ===================== FLASK ROUTES =====================


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/generate", methods=["POST"])
def generate_book():
    data = request.json
    title = data.get("title", "").strip()
    if not title:
        return jsonify({"error": "Title is required"}), 400

    pages = int(data.get("pages", 150))
    if pages < 20 or pages > 500:
        return jsonify({"error": "Pages must be between 20 and 500"}), 400

    active_jobs = sum(1 for j in JOBS.values() if j["status"] == "running")
    if active_jobs >= 3:
        return jsonify({"error": "Server busy. Please try again shortly."}), 429

    job_id = str(uuid.uuid4())
    JOBS[job_id] = {
        "id": job_id,
        "status": "queued",
        "progress": 0,
        "logs": [],
        "params": data,
        "created_at": now_iso()
    }

    thread = threading.Thread(target=run_book_job, args=(job_id, data))
    thread.daemon = True
    thread.start()

    return jsonify({"job_id": job_id})


@app.route("/api/job/<job_id>")
def get_job(job_id):
    job = JOBS.get(job_id)
    if not job:
        return jsonify({"error": "Not found"}), 404
    resp = {
        "id": job["id"],
        "status": job["status"],
        "progress": job["progress"],
        "title": job.get("title"),
        "subtitle": job.get("subtitle"),
        "pages": job.get("pages"),
        "chapter_count": job.get("chapter_count"),
        "word_count": job.get("word_count"),
        "error": job.get("error"),
        "created_at": job.get("created_at"),
        "completed_at": job.get("completed_at"),
        "log_count": len(job.get("logs", []))
    }
    if job.get("preview"):
        resp["preview"] = job["preview"]
    return jsonify(resp)


@app.route("/api/job/<job_id>/logs")
def job_logs(job_id):
    def generate():
        last = 0
        while True:
            job = JOBS.get(job_id)
            if not job:
                yield f"data: {json.dumps({'error': 'not found'})}\n\n"
                break
            logs = job.get("logs", [])
            while last < len(logs):
                yield f"data: {json.dumps(logs[last])}\n\n"
                last += 1
            if job["status"] in ("complete", "error"):
                yield f"data: {json.dumps({'done': True, 'status': job['status'], 'progress': job['progress']})}\n\n"
                break
            time.sleep(0.4)
    return Response(generate(), mimetype="text/event-stream")


@app.route("/api/job/<job_id>/download/<format>")
def download_book(job_id, format):
    job = JOBS.get(job_id)
    if not job or job["status"] != "complete":
        return jsonify({"error": "Book not ready"}), 404

    ext = format.lower()
    path_key = f"{ext}_path"
    mime_map = {
        "pdf": "application/pdf",
        "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "epub": "application/epub+zip"
    }
    if ext not in mime_map:
        return jsonify({"error": "Invalid format"}), 400

    path = job.get(path_key)
    if not path or not Path(path).exists():
        return jsonify({"error": "File not found"}), 404

    safe_title = re.sub(r'[^\w\s-]', '', job["title"]
                        ).strip().replace(' ', '_')
    return send_file(path, as_attachment=True,
                     download_name=f"{safe_title}.{ext}",
                     mimetype=mime_map[ext])


@app.route("/api/health")
def health():
    # Quick test of Pollinations text API
    pollinations_ok = False
    try:
        r = requests.get(
            "https://text.pollinations.ai/hello?model=openai", timeout=8)
        pollinations_ok = r.status_code == 200
    except:
        pass

    return jsonify({
        "status": "ok",
        "ai_primary": "groq" if groq_client else "pollinations",
        "groq": groq_client is not None,
        "groq_model": GROQ_MODEL if groq_client else None,
        "pollinations_text": pollinations_ok,
        "pollinations_image": True,  # always available, URL-based
        "unsplash": bool(UNSPLASH_KEY),
        "pexels": bool(PEXELS_KEY),
        "version": "2.1.0",
        "active_jobs": sum(1 for j in JOBS.values() if j["status"] == "running")
    })


@app.route("/api/genres")
def get_genres():
    return jsonify(list(GENRE_PROFILES.keys()))


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
