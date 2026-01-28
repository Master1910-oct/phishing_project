import re, urllib.parse

def analyze_url(url):
    score = 0
    parsed = urllib.parse.urlparse(url)

    if not url.startswith("https"):
        score += 1
    if len(url) > 75:
        score += 1
    if re.search(r"\d+\.\d+\.\d+\.\d+", url):
        score += 1
    if "@" in url or "-" in parsed.netloc:
        score += 1

    return score
