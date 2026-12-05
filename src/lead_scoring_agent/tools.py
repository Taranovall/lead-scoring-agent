"""Read-only tools the agent may call.

Safeguard: every tool here is a pure function over the lead data. None of them
can write files, send messages or reach external systems, so the agent cannot
take actions outside its scope even if a lead message tries to instruct it to.
"""

import re
from operator import contains

from langchain_core.tools import tool

FREE_EMAIL_DOMAINS = {
    "gmail.com", "yahoo.com", "hotmail.com", "outlook.com", "icloud.com",
    "aol.com", "proton.me", "protonmail.com", "mail.ru", "yandex.ru", "gmx.de",
}
DISPOSABLE_HINTS = ("mailinator", "tempmail", "10minutemail", "guerrillamail", "trashmail")
SPAM_KEYWORDS = (
    "crypto", "seo", "backlinks", "guaranteed", "casino",
    "investment opportunity", "click here", "limited offer",
)
MIN_LETTERS_FOR_CAPS_CHECK = 20
CAPS_RATIO_THRESHOLD = 0.3


@tool
def inspect_email_domain(email: str) -> dict:
    """Classify the sender's email domain: corporate, free webmail or disposable."""
    domain = email.rsplit("@", 1)[-1].lower().strip()
    if any(hint in domain for hint in DISPOSABLE_HINTS):
        kind = "disposable"
    elif domain in FREE_EMAIL_DOMAINS:
        kind = "free_webmail"
    else:
        kind = "corporate"
    return {"domain": domain, "kind": kind}

@tool
def extract_buying_signals(message: str) -> dict:
    """Extract simple buying signals from the lead message: team size, seats, budget, timeline, security asks."""
    text = message.lower()
    numbers = [int(n.replace(",", "")) for n in re.findall(r"\b\d[\d,]*\b", text)]
    return {
        "mentions_pricing": any(w in text for w in ("price", "pricing", "cost", "quote", "budget")),
        "mentions_timeline": any(
            w in text for w in ("by end of", "this month", "next week", "q1", "q2", "q3", "q4", "deadline", "asap")),
        "mentions_security": any(w in text for w in ("sso", "soc 2", "soc2", "gdpr", "security", "saml")),
        "largest_number": max(numbers) if numbers else None,
        "has_links": "http" in text or "www." in text,
    }

@tool
def detect_spam_markers(message: str) -> list[str]:
    """Detect spam markers in the lead message: links, spam keywords and excessive capital letters."""
    text = message.lower()                      
    markers: list[str] = []                     

    if "http" in text or "www." in text:        
        markers.append("contains_links")

    for keyword in SPAM_KEYWORDS:
        if keyword in text:                     
            markers.append(f"keyword:{keyword}")

    letters = [c for c in message if c.isalpha()]          
    if len(letters) >= MIN_LETTERS_FOR_CAPS_CHECK:        
        caps_ratio = sum(1 for c in letters if c.isupper()) / len(letters)   
        if caps_ratio > CAPS_RATIO_THRESHOLD:
            markers.append("too_many_capital_letters")

    return markers

TOOLS = [inspect_email_domain, extract_buying_signals, detect_spam_markers]
