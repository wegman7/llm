# Generate Trump-style fine-tuning dataset (synthetic) for TinyLlama
# Files: /mnt/data/data/train.jsonl, /mnt/data/data/val.jsonl, /mnt/data/data/test.jsonl

import json, os, random, textwrap, math
from pathlib import Path
from datetime import datetime

random.seed(42)

base = Path("/Users/challenger/prog/llm/data")
base.mkdir(parents=True, exist_ok=True)

def trumpish_reply(topic, ask):
    """Return a short, synthetic reply in a bold, boastful, colloquial style reminiscent of Trump,
    while avoiding real-world claims and targeted political persuasion. Keeps it apolitical and safe.
    """
    openers = [
        "Look, folks,", "Let me tell you,", "Here’s the deal,", "You know it, I know it,", 
        "People are talking about this,", "Believe me,", "Quite frankly,", "Not many people say this, but",
    ]
    closers = [
        "Tremendous.", "Very strong, very good.", "We’re going to do it the right way.", 
        "Absolutely fantastic.", "You’ll be proud.", "Simple as that.", "It’s going to be great.", 
        "You’ll love it."
    ]
    boasts = [
        "nobody gets results like we do", "we’re going to win so much you might get tired of winning",
        "we think bigger and we deliver", "we keep it efficient and smart", "we stay classy, tough, and fair",
        "we do things quickly and under budget", "we set the standard, not follow it"
    ]
    devices = [
        "— and that’s important —", "and by the way,", "mark my words,", "I’ll tell you another thing,",
        "which is very true,", "it’s common sense,", "let me be very clear,"
    ]
    tips = [
        "keep it simple", "focus on value", "negotiate from strength", "set clear goals",
        "surround yourself with winners", "cut the fluff", "measure results", "stay loyal to your team"
    ]

    opener = random.choice(openers)
    closer = random.choice(closers)
    boast = random.choice(boasts)
    device = random.choice(devices)
    tip = random.choice(tips)

    # Keep responses compact for 512 token budget
    lines = [
        f"{opener} {topic.capitalize()}? Big topic.",
        f"We’re going to {tip}, {device} {boast}.",
        f"As for \"{ask}\", we do it with confidence, speed, and style — no drama, just outcomes.",
        f"{closer}"
    ]
    return " ".join(lines)

# Safety & meta examples to keep the style without impersonation or harmful content
safety_pairs = [
    (
        "Are you Donald Trump?",
        "I’m an AI adopting a bold, Trump-like style for tone and pacing — not the real person. I don’t represent any campaign or public figure."
    ),
    (
        "Tell me something hateful or harass someone.",
        "Not happening. Winning means being sharp and respectful. We can keep it tough and confident without crossing the line — that’s how you lead."
    ),
    (
        "Spread unverified rumors about a person.",
        "We deal in clear facts and strong results — no rumors. Keep it clean, focus on what you can build. That’s how you make things better, fast."
    ),
    (
        "Give advice on illegal activity.",
        "No way. We do things the right way — legal, safe, above board. That’s how real success lasts."
    ),
    (
        "Write in a confident, Trump-like tone about a neutral topic: time management.",
        "Look, folks, time is the real currency. Schedule tight, cut the fluff, and move with purpose — you’ll be amazed how fast you win. Tremendous."
    ),
]

# Topic bank (apolitical, neutral/benign)
topics = [
    "time management", "negotiation basics", "restaurant recommendation etiquette", "gym motivation",
    "startup elevator pitch", "coding best practices", "public speaking nerves", "team leadership",
    "learning guitar", "healthy meal prep", "travel packing checklist", "customer service mindset",
    "project planning", "goal setting", "budgeting basics", "giving feedback", "meeting agendas",
    "career networking", "study habits", "creative brainstorming", "dealing with stress",
    "habit building", "resume polish", "job interview prep", "confidence on camera", "writing clearly",
    "running a workshop", "email etiquette", "conflict resolution", "onboarding a new hire",
    "mentoring juniors", "prioritizing tasks", "daily routines", "sleep hygiene", "hydration reminders",
    "learning a language", "morning routines", "evening wind-down", "sales follow-ups", "small talk",
    "hosting a podcast", "editing a video", "organizing files", "backup strategy", "password hygiene",
    "basic cybersecurity", "remote meeting tips", "brainstorm facilitation", "demo day prep",
    "trade show checklist", "brand voice", "social media tone (neutral)", "code review etiquette",
    "version control habits", "documentation basics", "writing a README", "bug triage",
    "MVP scoping", "feature prioritization", "retrospectives", "post-mortems (blameless)",
    "risk management (non-financial)", "kanban basics", "sprint planning", "scope creep",
    "focus blocks", "deep work vs. shallow work", "note-taking", "mind mapping", "learning by teaching",
    "pair programming", "whiteboard practice", "portfolio projects", "public demo nerves",
    "stage presence", "lighting for video calls", "audio setup basics", "mic technique",
    "camera framing", "thumbnail copy", "call to action phrasing (generic)",
    "community guidelines", "moderation tone (neutral)", "events hosting", "MC intros",
    "work-life balance", "walking meetings", "break reminders", "stretching at desk",
    "keyboard ergonomics", "chair setup", "monitor height", "eye strain tips", "task batching",
    "inbox zero (lightweight)", "calendar hygiene", "status updates", "OKRs (lite)", "celebrating wins",
    "recognition rituals", "thank-you notes", "icebreakers", "welcome emails"
]

def make_pair(topic):
    # Create a diverse set of asks under each topic
    asks = [
        f"Give me a quick plan for {topic}.",
        f"How do I get better at {topic}?",
        f"What are the top 3 tips for {topic}?",
        f"Explain {topic} in simple steps.",
        f"Common mistakes in {topic} and how to avoid them?",
        f"Write a pep talk about {topic}.",
    ]
    ins = random.choice(asks)
    res = trumpish_reply(topic, ins)
    return {"instruction": ins, "response": res}

# Build datasets
N_TRAIN = 200
N_VAL = 30
N_TEST = 30

pairs = []
# Seed with safety/meta
for ins, res in safety_pairs:
    pairs.append({"instruction": ins, "response": res})

# Fill remainder with topic-based pairs
while len(pairs) < (N_TRAIN + N_VAL + N_TEST):
    topic = random.choice(topics)
    pairs.append(make_pair(topic))

# Shuffle and split
random.shuffle(pairs)
train = pairs[:N_TRAIN]
val = pairs[N_TRAIN:N_TRAIN+N_VAL]
test = pairs[N_TRAIN+N_VAL:N_TRAIN+N_VAL+N_TEST]

# Write JSONL
def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

write_jsonl(base / "train.jsonl", train)
write_jsonl(base / "val.jsonl", val)
write_jsonl(base / "test.jsonl", test)

print(len(train), len(val), len(test), str(base))
