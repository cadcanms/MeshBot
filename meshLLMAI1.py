import asyncio
import psutil
import socket
import subprocess
import time
import re
import urllib.parse
import ssl
import json
import os
from collections import defaultdict, deque
from meshcore import MeshCore, EventType

import aiohttp  # for talking to LM Studio

CADCAN_CHAN = 1    # CadCan main channel index
TESTING_CHAN = 2   # Testing channel index
BOT_DEVICE_NAME = "MeshCore-InuredBot"

# MeshCore message constraints
MESHCORE_MSG_LIMIT = 140          # absolute maximum characters (MeshCore limit)
MESHCORE_CHUNK_LIMIT = 120        # target chunk size to leave room for prefixes
CHUNK_DELAY_SECONDS = 6           # delay between sending chunks

# LM Studio config
LMSTUDIO_BASE_URL = "http://192.168.2.116:1234/v1/chat/completions"
LMSTUDIO_MODEL_ID = "deepseek/deepseek-r1-0528-qwen3-8b"

# Per-user conversational context
MAX_CONTEXT_MESSAGES = 20  # total messages (user + assistant) kept per user
USER_CONTEXT = defaultdict(lambda: deque(maxlen=MAX_CONTEXT_MESSAGES))

# ----------------------------------------
# Route tracking state (centralized across all channels)
# ----------------------------------------
ROUTE_NODE_COUNTS = defaultdict(int)   # how often each node is a transit hop (excludes endpoints)
ROUTE_ENDPOINT_COUNTS = defaultdict(int)  # how often each node is source/destination
ROUTE_EDGE_COUNTS = defaultdict(int)   # how often edge (A -> B) appears
ROUTE_PATH_COUNTS = defaultdict(int)   # how often full path is seen
ROUTE_HOP_DIST = defaultdict(int)      # hop count distribution (path_len -> count)
ROUTE_DATA_FILE = "route_data.json"    # file to persist route data
ROUTE_EVENTS_FILE = "route_events.jsonl"  # JSONL file for raw per-message path dataset

def load_route_data():
    """Load route tracking data from disk if it exists"""
    if os.path.exists(ROUTE_DATA_FILE):
        try:
            with open(ROUTE_DATA_FILE, 'r') as f:
                data = json.load(f)
                ROUTE_NODE_COUNTS.update({k: int(v) for k, v in data.get("nodes", {}).items()})
                ROUTE_ENDPOINT_COUNTS.update({k: int(v) for k, v in data.get("endpoints", {}).items()})
                ROUTE_EDGE_COUNTS.update({tuple(k): int(v) for k, v in data.get("edges", {}).items()})
                ROUTE_PATH_COUNTS.update({tuple(k): int(v) for k, v in data.get("paths", {}).items()})
                ROUTE_HOP_DIST.update({k: int(v) for k, v in data.get("hop_dist", {}).items()})
                print(f"[ROUTE] Loaded: {len(ROUTE_NODE_COUNTS)} transit nodes, {len(ROUTE_ENDPOINT_COUNTS)} endpoints, {len(ROUTE_EDGE_COUNTS)} edges, {sum(ROUTE_HOP_DIST.values())} messages")
        except Exception as e:
            print(f"[ROUTE] Error loading: {e}")

def save_route_data():
    """Save route tracking data to disk"""
    try:
        # Convert hop_dist keys to strings for JSON (JSON keys must be strings)
        # But keep them as integers in memory for comparison
        hop_dist_for_json = {str(k): int(v) for k, v in ROUTE_HOP_DIST.items()}
        
        data = {
            "nodes": dict(ROUTE_NODE_COUNTS),  # transit nodes only
            "endpoints": dict(ROUTE_ENDPOINT_COUNTS),  # source/destination nodes
            "edges": {list(k): v for k, v in ROUTE_EDGE_COUNTS.items()},
            "paths": {list(k): v for k, v in ROUTE_PATH_COUNTS.items()},
            "hop_dist": hop_dist_for_json
        }
        
        # Count what we're saving
        node_count = len(data["nodes"])
        endpoint_count = len(data["endpoints"])
        edge_count = len(data["edges"])
        path_count = len(data["paths"])
        hop_count = sum(data["hop_dist"].values())
        
        with open(ROUTE_DATA_FILE, 'w') as f:
            json.dump(data, f, indent=2)  # Pretty print for readability
        
        print(f"[ROUTE] Saved: {node_count} transit nodes, {endpoint_count} endpoints, {edge_count} edges, {path_count} paths, {hop_count} total hops")
        
        # Debug: show sample data if we have nodes
        if node_count > 0:
            top_nodes = sorted(ROUTE_NODE_COUNTS.items(), key=lambda x: x[1], reverse=True)[:3]
            print(f"[ROUTE] Top transit nodes: {dict(top_nodes)}")
    except Exception as e:
        print(f"[ROUTE] Error saving: {e}")
        import traceback
        traceback.print_exc()

def log_route_event(data, hop_ids):
    """Append a single routing observation as a JSON line for dataset analysis"""
    try:
        event_record = {
            "timestamp": time.time(),
            "path": hop_ids,
            "num_hops": len(hop_ids) - 1,  # number of hops (edges) = nodes - 1
            "src": hop_ids[0] if hop_ids else None,
            "dst": hop_ids[-1] if len(hop_ids) >= 2 else None,
            "transit_nodes": hop_ids[1:-1] if len(hop_ids) > 2 else [],  # nodes that forwarded (exclude src/dst)
            "raw_meta": {
                "trace_id": data.get("id") or data.get("trace_id"),
                "snr": data.get("snr"),
                "rssi": data.get("rssi"),
                "channel": data.get("channel"),
            },
        }
        with open(ROUTE_EVENTS_FILE, "a", encoding="utf-8") as f:
            json.dump(event_record, f)
            f.write("\n")
    except Exception as e:
        print(f"[ROUTE] Error logging route event: {e}")

# Regex patterns for extracting paths from text
ROUTE_LINE_RE = re.compile(r"(?:route|path|via)\s*:?\s*\[?([0-9A-Fa-fx:\-\>\s,\[\]]+)\]?", re.I)
NODE_TOKEN_RE = re.compile(r"(?:0x)?([0-9A-Fa-f]{2,16})", re.I)

def extract_path_from_message(msg, event=None, text=None):
    """
    Comprehensive path extraction - tries multiple locations and formats.
    Returns list of node IDs like ['12AB','34CD','89EF'] or None.
    """
    # 1) Direct fields in message payload
    for key in ["route", "path", "hops", "routing_path", "route_path", "via", "via_nodes", "hop_list", "node_path", "repeater_path"]:
        seq = msg.get(key)
        if seq:
            if isinstance(seq, list) and len(seq) >= 2:
                # Extract node IDs from list
                nodes = []
                for item in seq:
                    if isinstance(item, dict):
                        node_id = (item.get("pubkey_prefix") or 
                                  item.get("key") or 
                                  item.get("node_id") or 
                                  item.get("id") or
                                  item.get("node") or
                                  str(item))
                    else:
                        node_id = str(item)
                    if node_id:
                        # Normalize to uppercase 2-char short ID
                        short_id = node_id[:2].upper() if len(node_id) >= 2 else node_id.upper()
                        nodes.append(short_id)
                if len(nodes) >= 2:
                    return nodes
    
    # 2) Check event object itself (not just payload)
    if event:
        # Try event.meta or event.extra
        for attr in ["meta", "extra", "headers"]:
            meta = getattr(event, attr, None)
            if isinstance(meta, dict):
                for key in ["route", "path", "hops", "via", "routing_path"]:
                    seq = meta.get(key)
                    if isinstance(seq, list) and len(seq) >= 2:
                        nodes = [str(x).upper()[:2] if len(str(x)) >= 2 else str(x).upper() for x in seq]
                        if len(nodes) >= 2:
                            return nodes
        
        # Try direct attributes
        for attr in ["hops", "forwarders", "relays", "path", "route"]:
            seq = getattr(event, attr, None)
            if isinstance(seq, list) and len(seq) >= 2:
                nodes = [str(x).upper()[:2] if len(str(x)) >= 2 else str(x).upper() for x in seq]
                if len(nodes) >= 2:
                    return nodes
    
    # 3) Parse from text payload (e.g., "Route: [12AB -> 34CD -> 89EF]")
    if text:
        match = ROUTE_LINE_RE.search(text)
        if match:
            tokens = NODE_TOKEN_RE.findall(match.group(1))
            if len(tokens) >= 2:
                # Normalize to 2-char uppercase
                nodes = [t.upper()[:2] if len(t) >= 2 else t.upper() for t in tokens]
                return nodes
    
    # 4) Try nested structures in message
    for key in msg.keys():
        val = msg[key]
        if isinstance(val, dict):
            for nested_key in ["path", "route", "hops", "via"]:
                nested_seq = val.get(nested_key)
                if isinstance(nested_seq, list) and len(nested_seq) >= 2:
                    nodes = [str(x).upper()[:2] if len(str(x)) >= 2 else str(x).upper() for x in nested_seq]
                    if len(nodes) >= 2:
                        return nodes
    
    return None

# Load existing data on startup
load_route_data()

# ----------------------------------------
# Helper functions for system stats
# ----------------------------------------

def get_cpu_temp():
    try:
        out = subprocess.check_output(["vcgencmd", "measure_temp"]).decode().strip()
        if out.startswith("temp="):
            temp = out.replace("temp=", "").replace("'C", "")
            return f"{float(temp):.1f}°C"
    except Exception:
        pass

    try:
        temps = psutil.sensors_temperatures()
        for name, entries in temps.items():
            if entries:
                return f"{entries[0].current:.1f}°C"
    except Exception:
        pass

    return "Unavailable"

def get_cpu_load():
    try:
        load1, load5, load15 = psutil.getloadavg()
        return f"{load1:.2f} (1m), {load5:.2f} (5m), {load15:.2f} (15m)"
    except Exception:
        return "Unavailable"

def get_ram_usage():
    try:
        mem = psutil.virtual_memory()
        used = mem.used / (1024**3)
        total = mem.total / (1024**3)
        percent = mem.percent
        return f"{used:.2f}GB / {total:.2f}GB ({percent}%)"
    except Exception:
        return "Unavailable"

def get_disk_usage():
    try:
        disk = psutil.disk_usage("/")
        used = disk.used / (1024**3)
        total = disk.total / (1024**3)
        percent = disk.percent
        return f"{used:.2f}GB / {total:.2f}GB ({percent}%)"
    except Exception:
        return "Unavailable"

def get_uptime():
    try:
        boot = psutil.boot_time()
        uptime = time.time() - boot
        hours = int(uptime // 3600)
        mins = int((uptime % 3600) // 60)
        return f"{hours}h {mins}m"
    except Exception:
        return "Unavailable"

def get_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        pass

    try:
        return socket.gethostbyname(socket.gethostname())
    except Exception:
        return "Unavailable"

# ----------------------------------------
# User context helpers
# ----------------------------------------

def get_user_id(msg: dict) -> str:
    """
    Derive a stable per-user key.

    Preferred order:
      1) Explicit username/display_name fields (if MeshCore provides them)
      2) pubkey_prefix
      3) Name prefix in text, e.g. 'NISMO: @[InuredBot]!ai hi'
      4) 'unknown' as an absolute last resort
    """
    explicit = msg.get("username") or msg.get("display_name")
    if explicit:
        return explicit

    src = msg.get("pubkey_prefix")
    if src:
        return src

    text = msg.get("text") or ""
    colon_idx = text.find(":")
    if colon_idx != -1:
        candidate = text[:colon_idx].strip()
        if candidate:
            return candidate

    return "unknown"

def get_history_for_user(user_id: str):
    """
    Return a list of prior chat messages (role/content) for this user,
    or None if no history.
    """
    history = USER_CONTEXT.get(user_id)
    if not history:
        return None
    # Return as a normal list so we can pass it directly into the LLM payload
    return list(history)

def append_history(user_id: str, role: str, content: str):
    """
    Append a single message to the user's context, respecting MAX_CONTEXT_MESSAGES.
    """
    if not content:
        return
    USER_CONTEXT[user_id].append({"role": role, "content": content})

# ----------------------------------------
# LLM helpers
# ----------------------------------------

def strip_think_blocks(content: str) -> str:
    """
    Remove any <think> ... </think> blocks, and also handle dangling <think>
    with no closing tag. Ensures no chain-of-thought is ever forwarded.
    Also removes common reasoning patterns that might appear without tags.
    """
    # Remove well-formed <think>...</think> (case-insensitive, multi-line)
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL | re.IGNORECASE)
    # Remove anything from a dangling <think> to the first occurrence of actual content
    # Look for common reasoning starters and remove everything up to the first real content
    if "<think>" in content.lower():
        # Find the position of <think>
        match = re.search(r"<think>", content, re.IGNORECASE)
        if match:
            # Try to find where actual content starts (look for emoji, or common alert keywords)
            after_tag = content[match.end():]
            # Look for first occurrence of actual content indicators
            content_start = re.search(
                r"(🟡|🟠|🔴|🔵|area:|what:|when:|winter|storm|warning|alert)", 
                after_tag, 
                re.IGNORECASE
            )
            if content_start:
                # Keep everything before <think> and after the content start
                content = content[:match.start()] + after_tag[content_start.start():]
            else:
                # No content found after tag, remove everything from tag onwards
                content = content[:match.start()]
    
    # Also remove common reasoning patterns that might appear without tags
    reasoning_patterns = [
        r"first,?\s+the\s+user\s+wants.*?(?=\n|🟡|🟠|🔴|🔵|area:|what:|when:)",
        r"i\s+need\s+to.*?(?=\n|🟡|🟠|🔴|🔵|area:|what:|when:)",
        r"let\s+me\s+outline.*?(?=\n|🟡|🟠|🔴|🔵|area:|what:|when:)",
        r"check\s+character\s+count.*?(?=\n|🟡|🟠|🔴|🔵|area:|what:|when:)",
    ]
    for pattern in reasoning_patterns:
        content = re.sub(pattern, "", content, flags=re.DOTALL | re.IGNORECASE)
    
    return content.strip()

async def query_lmstudio(
    session: aiohttp.ClientSession,
    user_text: str,
    system_extra: str = None,
    max_tokens: int = 2000,
    history=None,
    user_id: str | None = None,
) -> str:
    """
    Send the user's text to LM Studio's /v1/chat/completions
    and return the assistant's reply text (still including any <think>).

    `history` should be a list of {"role": "...", "content": "..."} items
    representing prior turns for this specific user.
    `user_id` is the sender's callsign/username on the mesh, if known.
    """

    base_system = (
        "You are meshLLM, a concise assistant living inside a MeshCore radio network. "
        "Respond ONLY with direct, plain-text answers. "
        "Do NOT include reasoning, chain-of-thought, or <think> tags. "
        "Keep replies compact. You may be lightly playful or snarky, but not mean."
    )
    if user_id:
        base_system += (
            f" The current user's callsign on the mesh is '{user_id}'. "
            "You may use this name when addressing them."
        )
    if system_extra:
        base_system += " " + system_extra

    messages = [
        {
            "role": "system",
            "content": base_system,
        }
    ]

    # Inject per-user conversational history (if any)
    if history:
        messages.extend(history)

    messages.append({"role": "user", "content": user_text})

    payload = {
        "model": LMSTUDIO_MODEL_ID,
        "messages": messages,
        "temperature": 0.4,
        "max_tokens": max_tokens,
        "stream": False,
        "response_format": {"type": "text"},  # prevent chain-of-thought leaks in normal models
    }

    try:
        async with session.post(
            LMSTUDIO_BASE_URL,
            json=payload,
            timeout=60,
        ) as resp:
            if resp.status != 200:
                text = await resp.text()
                return f"LLM error: HTTP {resp.status}: {text[:200]}"

            data = await resp.json()
            choices = data.get("choices", [])
            if not choices:
                return "LLM error: empty response from server."

            message = choices[0].get("message", {})
            content = message.get("content", "").strip()

            if not content:
                return "LLM error: response contained no content."

            return content

    except asyncio.TimeoutError:
        return "LLM error: request timed out."
    except aiohttp.ClientError as e:
        return f"LLM error: {type(e).__name__}: {e}"
    except Exception as e:
        return f"LLM error: unexpected exception: {type(e).__name__}: {e}"

async def make_short_answer(
    session: aiohttp.ClientSession,
    original_answer: str,
    char_limit: int = MESHCORE_MSG_LIMIT,
    is_multistep: bool = False,
) -> str:
    """
    Compress original_answer into a single concise reply that fits within
    char_limit characters. Single-pass behaviour (like your earlier working
    version), with:
      - Explicit short-answer instructions
      - Fallback to truncating original_answer if model only returns <think>
      - smart_truncate as a last-resort if model slightly overshoots
    """
    # Build a focused system_extra to nudge it, but not over-constrain
    system_extra = (
        "You specialize in compressing answers into short, direct replies. "
        f"Keep your entire reply within about {char_limit} characters. "
        "Keep the key idea, remove filler. "
        "Do NOT mention that you are summarizing or shortening. "
        "Output plain text only, no bullet points, no markup."
    )

    if is_multistep:
        system_extra += (
            " If the question clearly has multiple steps or topics, focus on the "
            "most useful core advice. If you truly cannot cover it within the "
            f"limit, you may briefly hint that '!ai+' gives more detail, but only "
            "if you can stay under the character limit."
        )

    prompt = (
        f"Rewrite the following answer as a single concise reply that fits within "
        f"{char_limit} characters. Keep the key idea, remove filler.\n\n"
        f"Original answer:\n{original_answer}"
    )

    raw = await query_lmstudio(
        session,
        prompt,
        system_extra=system_extra,
        max_tokens=400,
        history=None,   # summarization should not depend on per-user convo
        user_id=None,   # summarizer does not need user name
    )
    text = strip_think_blocks(raw).strip()

    if not text:
        # Model only gave <think> or empty. Fall back to truncating the original
        print(
            "Summarizer produced no visible content; "
            "falling back to smart_truncate(original_answer)."
        )
        return smart_truncate(original_answer, char_limit)

    if len(text) > char_limit:
        print(
            f"Summarizer output too long (len={len(text)}); "
            "applying smart_truncate as safety net."
        )
        text = smart_truncate(text, char_limit)

    return text

# ----------------------------------------
# Chunking / shortening for MeshCore
# ----------------------------------------

def chunk_for_mesh(text: str, max_len: int = MESHCORE_CHUNK_LIMIT):
    """
    Split text into chunks that fit within max_len characters.
    Splits at newlines first, then at word boundaries to avoid truncation.
    """
    chunks = []
    current = ""

    for line in text.splitlines():
        # If line fits, add it to current chunk
        if len(current) + len(line) + (1 if current else 0) <= max_len:
            current += (("\n" if current else "") + line)
        else:
            # Save current chunk if it exists
            if current:
                chunks.append(current)
                current = ""

            # If line exceeds max_len, split it at word boundaries
            if len(line) > max_len:
                words = line.split()
                line_chunk = ""
                for word in words:
                    # Check if adding this word would exceed limit
                    test_chunk = (line_chunk + " " + word).strip() if line_chunk else word
                    if len(test_chunk) <= max_len:
                        line_chunk = test_chunk
                    else:
                        # Save current line chunk and start new one
                        if line_chunk:
                            chunks.append(line_chunk)
                        line_chunk = word
                        # If a single word exceeds limit, truncate it (edge case)
                        if len(line_chunk) > max_len:
                            chunks.append(line_chunk[:max_len])
                            line_chunk = ""
                # Add remaining line chunk to current
                if line_chunk:
                    current = line_chunk
            else:
                # Line fits, add to current
                current = line

    if current:
        chunks.append(current)

    # Final pass: ensure all chunks are within limit (safety net)
    normalized = []
    for ch in chunks:
        if len(ch) <= max_len:
            normalized.append(ch)
        else:
            # Split remaining oversized chunks at word boundaries
            words = ch.split()
            word_chunk = ""
            for word in words:
                test_chunk = (word_chunk + " " + word).strip() if word_chunk else word
                if len(test_chunk) <= max_len:
                    word_chunk = test_chunk
                else:
                    if word_chunk:
                        normalized.append(word_chunk)
                    word_chunk = word
                    if len(word_chunk) > max_len:
                        normalized.append(word_chunk[:max_len])
                        word_chunk = ""
            if word_chunk:
                normalized.append(word_chunk)

    return normalized

def smart_truncate(text: str, max_len: int) -> str:
    """
    Truncate text to max_len with a preference for sentence or word boundaries.
    Appends an ellipsis if truncated. Used only as a last-resort safety net.
    Returns the truncated text, and will have ellipsis appended if truncated.
    """
    text = text.strip()
    if len(text) <= max_len:
        return text

    ellipsis = " …"
    allowed = max_len - len(ellipsis)
    if allowed <= 0:
        return text[:max_len]

    snippet = text[:allowed]

    # Try to cut at a sentence-ending punctuation
    sentence_endings = [".", "!", "?", "。", "！", "？"]
    best_idx = -1
    for ch in sentence_endings:
        idx = snippet.rfind(ch)
        if idx > best_idx:
            best_idx = idx

    if best_idx >= 20:
        cut_at = best_idx + 1
    else:
        # Fall back to last space
        last_space = snippet.rfind(" ")
        if last_space >= 20:
            cut_at = last_space
        else:
            cut_at = allowed

    trimmed = snippet[:cut_at].rstrip()
    return trimmed + ellipsis

# ----------------------------------------
# Weather functions
# ----------------------------------------

# Canadian city code mapping (common cities)
CANADIAN_CITY_CODES = {
    "toronto": "s0000001",
    "vancouver": "s0000043",
    "montreal": "s0000035",
    "calgary": "s0000047",
    "ottawa": "s0000061",
    "edmonton": "s0000048",
    "winnipeg": "s0000193",
    "quebec": "s0000020",
    "hamilton": "s0000053",
    "halifax": "s0000018",
    "victoria": "s0000777",
    "saskatoon": "s0000797",
    "regina": "s0000788",
    "london": "s0000054",
    "kitchener": "s0000055",
    "windsor": "s0000056",
    "oshawa": "s0000057",
    "barrie": "s0000058",
    "sudbury": "s0000059",
    "kingston": "s0000060",
}

async def get_weather_canada(session: aiohttp.ClientSession, location: str = "") -> str:
    """
    Fetch current weather using Environment and Climate Change Canada's weather service.
    Returns detailed current conditions from dd.weather.gc.ca/today/
    """
    import xml.etree.ElementTree as ET

    try:
        # Try to find city code from location name
        city_code = None
        city_display = location if location else "Location"
        location_lower = location.lower().strip() if location else ""

        # Check if location matches a known city
        for city_name, code in CANADIAN_CITY_CODES.items():
            if city_name in location_lower or location_lower in city_name:
                city_code = code
                city_display = city_name.capitalize()
                break

        # If no match and location provided, try to extract city name
        if not city_code and location:
            # Try first word as potential city name
            first_word = location.split()[0].lower() if location.split() else ""
            if first_word in CANADIAN_CITY_CODES:
                city_code = CANADIAN_CITY_CODES[first_word]
                city_display = first_word.capitalize()

        # If still no code, default to Toronto for testing, or return None
        if not city_code:
            if not location:
                # No location provided, try Toronto as default
                city_code = "s0000001"
                city_display = "Toronto"
            else:
                # Location provided but not found in our list
                return None

        # Province mapping for common cities (to prioritize correct province)
        city_to_province = {
            "toronto": "ON", "ottawa": "ON", "hamilton": "ON", "london": "ON",
            "kitchener": "ON", "windsor": "ON", "oshawa": "ON", "barrie": "ON",
            "sudbury": "ON", "kingston": "ON",
            "vancouver": "BC", "victoria": "BC",
            "montreal": "QC", "quebec": "QC",
            "calgary": "AB", "edmonton": "AB",
            "winnipeg": "MB",
            "saskatoon": "SK", "regina": "SK",
            "halifax": "NS"
        }

        # Determine likely province for this city
        likely_province = None
        if city_display.lower() in city_to_province:
            likely_province = city_to_province[city_display.lower()]

        # Build province list with likely province first
        all_provinces = ["ON", "BC", "QC", "AB", "MB", "SK", "NS", "NB", "NL", "PE", "YT", "NT", "NU"]
        if likely_province and likely_province in all_provinces:
            provinces = [likely_province] + [p for p in all_provinces if p != likely_province]
        else:
            provinces = all_provinces

        # Create a single session to reuse across all requests
        connector = aiohttp.TCPConnector(ssl=False)

        async with aiohttp.ClientSession(connector=connector) as ext_session:
            # Try citypage_weather XML format
            # Format: https://dd.weather.gc.ca/citypage_weather/xml/{PROVINCE}/{CITY_CODE}_e.xml
            for province in provinces:
                url = f"https://dd.weather.gc.ca/citypage_weather/xml/{province}/{city_code}_e.xml"

                try:
                    async with ext_session.get(url, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                        if resp.status == 200:
                            xml_content = await resp.text()

                            # Parse XML
                            try:
                                root = ET.fromstring(xml_content)

                                # Extract current conditions
                                # The structure varies, but typically has currentConditions or similar
                                current_conditions = root.find(".//currentConditions")
                                if current_conditions is None:
                                    # Try alternative structure - look for any element with "current" in name
                                    for elem in root.iter():
                                        if "current" in elem.tag.lower() or "observation" in elem.tag.lower():
                                            current_conditions = elem
                                            break

                                # Try to find temperature, condition, wind, etc.
                                temp = None
                                condition = None
                                wind_speed = None
                                wind_dir = None
                                humidity = None
                                pressure = None

                                # Helper function to search for element
                                def find_element(search_root, tags):
                                    """Search for element in current_conditions first, then root"""
                                    for tag in tags:
                                        if current_conditions is not None:
                                            elem = current_conditions.find(tag)
                                            if elem is not None and elem.text:
                                                return elem
                                        # Try in root with XPath
                                        elem = search_root.find(f".//{tag}")
                                        if elem is not None and elem.text:
                                            return elem
                                    return None

                                # Look for temperature (various possible tags)
                                temp_elem = find_element(root, ["temperature", "temp", "temperatureC", "tempC", "temperature/c", "temp/c"])
                                if temp_elem is not None:
                                    try:
                                        temp = float(temp_elem.text)
                                    except:
                                        pass

                                # Look for condition/weather
                                cond_elem = find_element(root, ["condition", "weather", "iconCode", "conditionCode", "summary"])
                                if cond_elem is not None:
                                    condition = cond_elem.text

                                # Look for wind speed
                                wind_elem = find_element(root, ["windSpeed", "wind", "windSpeedKmh", "windSpeedKph", "wind/speed"])
                                if wind_elem is not None:
                                    try:
                                        wind_speed = float(wind_elem.text)
                                    except:
                                        pass

                                # Look for wind direction
                                wind_dir_elem = find_element(root, ["windDir", "windDirection", "windDirFull", "wind/direction"])
                                if wind_dir_elem is not None:
                                    wind_dir = wind_dir_elem.text

                                # Look for humidity
                                hum_elem = find_element(root, ["humidity", "relativeHumidity", "humidex", "relativeHumidity/%"])
                                if hum_elem is not None:
                                    try:
                                        humidity = float(hum_elem.text)
                                    except:
                                        pass

                                # Look for sunrise and sunset
                                sunrise_elem = find_element(root, ["sunrise", "sunriseTime", "sunrise/time"])
                                sunset_elem = find_element(root, ["sunset", "sunsetTime", "sunset/time"])
                                sunrise_str = ""
                                sunset_str = ""

                                if sunrise_elem is not None and sunrise_elem.text:
                                    sunrise_str = sunrise_elem.text.strip()
                                    # Extract time if it's in ISO format
                                    if "T" in sunrise_str:
                                        sunrise_str = sunrise_str.split("T")[1][:5]
                                    elif ":" in sunrise_str:
                                        # Keep only time part if it's already formatted
                                        parts = sunrise_str.split()
                                        for part in parts:
                                            if ":" in part:
                                                sunrise_str = part[:5]
                                                break

                                if sunset_elem is not None and sunset_elem.text:
                                    sunset_str = sunset_elem.text.strip()
                                    # Extract time if it's in ISO format
                                    if "T" in sunset_str:
                                        sunset_str = sunset_str.split("T")[1][:5]
                                    elif ":" in sunset_str:
                                        # Keep only time part if it's already formatted
                                        parts = sunset_str.split()
                                        for part in parts:
                                            if ":" in part:
                                                sunset_str = part[:5]
                                                break

                                # Build result string with emojis
                                result_parts = [city_display]

                                if temp is not None:
                                    result_parts.append(f"🌡️ {int(temp)}°C")

                                if condition:
                                    result_parts.append(condition)

                                wind_info = []
                                if wind_speed is not None:
                                    wind_info.append(f"{int(wind_speed)}km/h")
                                if wind_dir:
                                    wind_info.append(wind_dir)

                                if wind_info:
                                    result_parts.append(f"💨 {' '.join(wind_info)}")

                                if humidity is not None:
                                    result_parts.append(f"💧 {int(humidity)}%")

                                if sunrise_str and sunset_str:
                                    result_parts.append(f"🌅 {sunrise_str} 🌇 {sunset_str}")

                                result = " ".join(result_parts)

                                if len(result) <= MESHCORE_MSG_LIMIT:
                                    return result
                                return smart_truncate(result, MESHCORE_MSG_LIMIT)

                            except ET.ParseError as parse_err:
                                print(f"[DEBUG] XML parse error for {url}: {parse_err}")
                                continue
                            except Exception as parse_err:
                                print(f"[DEBUG] Error parsing XML from {url}: {parse_err}")
                                continue

                except asyncio.TimeoutError:
                    continue
                except Exception as e:
                    print(f"[DEBUG] Error fetching {url}: {e}")
                    continue

            # If we get here, none of the provinces worked
            return None

    except Exception as e:
        print(f"[DEBUG] Canada weather error: {e}")
        return None

    return None

async def geocode_location(session: aiohttp.ClientSession, location: str) -> tuple:
    """
    Convert location name to latitude/longitude using Open-Meteo geocoding API.
    Returns (lat, lon) tuple or (None, None) if not found.
    """
    if not location:
        return (None, None)

    try:
        connector = aiohttp.TCPConnector(ssl=False)
        url = "https://geocoding-api.open-meteo.com/v1/search"
        params = {"name": location, "count": 1, "language": "en", "format": "json"}

        async with aiohttp.ClientSession(connector=connector) as ext_session:
            async with ext_session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    results = data.get("results", [])
                    if results:
                        first_result = results[0]
                        lat = first_result.get("latitude")
                        lon = first_result.get("longitude")
                        if lat and lon:
                            return (lat, lon)
    except Exception as e:
        print(f"[DEBUG] Geocoding error for '{location}': {e}")

    return (None, None)

async def get_weather_openmeteo(session: aiohttp.ClientSession, location: str = "") -> str:
    """
    Fetch current weather using Open-Meteo API (free, reliable, no API key).
    Returns detailed current conditions.
    """
    try:
        # Get coordinates
        lat, lon = await geocode_location(session, location)
        if not lat or not lon:
            # If location geocoding failed and location was provided, return None to try fallback
            if location:
                return None
            # If no location provided, try IP geolocation (default to a reasonable location)
            # For simplicity, we'll return None and fallback to wttr.in which handles IP geolocation better
            return None

        connector = aiohttp.TCPConnector(ssl=False)
        url = "https://api.open-meteo.com/v1/forecast"
        params = {
            "latitude": lat,
            "longitude": lon,
            "current": "temperature_2m,relative_humidity_2m,weather_code,wind_speed_10m,wind_direction_10m",
            "daily": "sunrise,sunset",
            "timezone": "auto",
            "forecast_days": 1
        }

        async with aiohttp.ClientSession(connector=connector) as ext_session:
            async with ext_session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    current = data.get("current", {})
                    daily = data.get("daily", {})

                    if not current:
                        return None

                    # Weather code to condition mapping (simplified WMO codes)
                    weather_code = current.get("weather_code", 0)
                    condition_map = {
                        0: "Clear", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
                        45: "Foggy", 48: "Depositing rime fog",
                        51: "Light drizzle", 53: "Moderate drizzle", 55: "Dense drizzle",
                        56: "Light freezing drizzle", 57: "Dense freezing drizzle",
                        61: "Slight rain", 63: "Moderate rain", 65: "Heavy rain",
                        66: "Light freezing rain", 67: "Heavy freezing rain",
                        71: "Slight snow", 73: "Moderate snow", 75: "Heavy snow",
                        77: "Snow grains", 80: "Slight rain showers", 81: "Moderate rain showers",
                        82: "Violent rain showers", 85: "Slight snow showers", 86: "Heavy snow showers",
                        95: "Thunderstorm", 96: "Thunderstorm with hail", 99: "Thunderstorm with heavy hail"
                    }
                    condition = condition_map.get(weather_code, "Unknown")

                    temp = current.get("temperature_2m", "?")
                    humidity = current.get("relative_humidity_2m", "?")
                    wind_speed_kmh = current.get("wind_speed_10m", 0)
                    wind_dir_deg = current.get("wind_direction_10m", 0)

                    # Get sunrise and sunset from daily data
                    sunrise_times = daily.get("sunrise", [])
                    sunset_times = daily.get("sunset", [])
                    sunrise_str = ""
                    sunset_str = ""

                    if sunrise_times and len(sunrise_times) > 0:
                        try:
                            # Extract time from ISO format (e.g., "2024-01-15T07:30:00" -> "07:30")
                            sunrise_iso = sunrise_times[0]
                            if "T" in sunrise_iso:
                                sunrise_str = sunrise_iso.split("T")[1][:5]
                            else:
                                sunrise_str = sunrise_iso[:5]
                        except:
                            pass

                    if sunset_times and len(sunset_times) > 0:
                        try:
                            sunset_iso = sunset_times[0]
                            if "T" in sunset_iso:
                                sunset_str = sunset_iso.split("T")[1][:5]
                            else:
                                sunset_str = sunset_iso[:5]
                        except:
                            pass

                    # Convert wind direction from degrees to compass direction
                    wind_dir_map = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
                                  "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
                    wind_dir = wind_dir_map[int((wind_dir_deg + 11.25) / 22.5) % 16] if wind_dir_deg else ""

                    # Build result with emojis
                    location_name = location if location else "Location"
                    result = f"{location_name}: 🌡️ {temp}°C {condition}"
                    if wind_dir:
                        result += f" 💨 {wind_speed_kmh}km/h {wind_dir}"
                    else:
                        result += f" 💨 {wind_speed_kmh}km/h"
                    result += f" 💧 {humidity}%"
                    if sunrise_str and sunset_str:
                        result += f" 🌅 {sunrise_str} 🌇 {sunset_str}"

                    if len(result) <= MESHCORE_MSG_LIMIT:
                        return result
                    return smart_truncate(result, MESHCORE_MSG_LIMIT)

    except asyncio.TimeoutError:
        print(f"[DEBUG] Open-Meteo weather timeout")
        return None
    except Exception as e:
        print(f"[DEBUG] Open-Meteo weather error: {e}")
        return None

    return None

async def get_weather(session: aiohttp.ClientSession, location: str = "") -> str:
    """
    Fetch current weather using Environment and Climate Change Canada first,
    then Open-Meteo, then wttr.in as fallbacks.
    Returns detailed current conditions only.
    """
    # Try Canadian weather service first
    result = await get_weather_canada(session, location)
    if result:
        return result

    # Fallback to Open-Meteo
    result = await get_weather_openmeteo(session, location)
    if result:
        return result

    # Fallback to wttr.in
    connector = None
    try:
        connector = aiohttp.TCPConnector(ssl=False)
        url = "https://wttr.in/"
        if location:
            url = f"https://wttr.in/{urllib.parse.quote(location)}"

        headers = {"User-Agent": "curl/7.68.0"}

        async with aiohttp.ClientSession(connector=connector) as ext_session:
            # Try JSON format first to get structured data
            params_json = {"format": "j1"}
            async with ext_session.get(url, params=params_json, headers=headers, timeout=aiohttp.ClientTimeout(total=15)) as resp:
                if resp.status == 200:
                    try:
                        data = await resp.json()

                        # Extract current weather with detailed info
                        current = data.get("current_condition", [{}])[0]
                        location_name = data.get("nearest_area", [{}])[0].get("areaName", [{}])[0].get("value", "Unknown")
                        temp_c = current.get("temp_C", "?")
                        feels_like = current.get("FeelsLikeC", "")
                        condition = current.get("weatherDesc", [{}])[0].get("value", "Unknown")
                        wind_speed_kmh = current.get("windspeedKmph", "?")
                        wind_dir = current.get("winddir16Point", "")
                        humidity = current.get("humidity", "?")

                        # Get sunrise and sunset from astronomy data
                        astronomy = data.get("weather", [{}])[0].get("astronomy", [{}])[0] if data.get("weather") else {}
                        sunrise = astronomy.get("sunrise", "")
                        sunset = astronomy.get("sunset", "")

                        # Build detailed current weather message with emojis
                        result = f"{location_name}: 🌡️ {temp_c}°C"
                        if feels_like and feels_like != temp_c:
                            result += f" (feels {feels_like}°C)"
                        result += f" {condition}"
                        if wind_dir:
                            result += f" 💨 {wind_speed_kmh}km/h {wind_dir}"
                        else:
                            result += f" 💨 {wind_speed_kmh}km/h"
                        result += f" 💧 {humidity}%"
                        if sunrise and sunset:
                            result += f" 🌅 {sunrise} 🌇 {sunset}"

                        # Ensure it fits within limit
                        if len(result) <= MESHCORE_MSG_LIMIT:
                            return result
                        return smart_truncate(result, MESHCORE_MSG_LIMIT)

                    except Exception as json_error:
                        print(f"[DEBUG] JSON parse failed: {json_error}, falling back to text format")
                        pass

            # Fallback: Use text format
            async with aiohttp.ClientSession(connector=connector) as ext_session:
                custom_format = "%l:+%C+%t+FeelsLike:%f+Wind:%w+Humidity:%h+Sunrise:%S+Sunset:%s"
                params = {"format": custom_format}

                async with ext_session.get(url, params=params, headers=headers, timeout=aiohttp.ClientTimeout(total=15)) as resp:
                    if resp.status == 200:
                        text = (await resp.text()).strip()
                        if text and len(text) > 5:
                            text = text.replace("+", " ").replace("  ", " ").strip()
                            text = " ".join(text.split())
                            if len(text) <= MESHCORE_MSG_LIMIT:
                                return text
                            return smart_truncate(text, MESHCORE_MSG_LIMIT)

            return f"Weather unavailable (HTTP {resp.status if 'resp' in locals() else 'unknown'})"
    except asyncio.TimeoutError:
        return "Weather: timeout"
    except aiohttp.ClientConnectorError as e:
        error_msg = str(e)
        if "SSL" in error_msg or "certificate" in error_msg.lower():
            return "Weather: SSL error (check network)"
        error_detail = error_msg[:60] if len(error_msg) > 60 else error_msg
        return f"Weather: connection failed ({error_detail})"
    except Exception as e:
        return f"Weather error: {type(e).__name__}: {str(e)[:50]}"

async def get_forecast_data_openmeteo(session: aiohttp.ClientSession, location: str = ""):
    """
    Fetch forecast data using Open-Meteo API.
    Returns a dict with forecast_3h, forecast_tomorrow, and warnings.
    """
    import datetime

    try:
        # Get coordinates
        lat, lon = await geocode_location(session, location)
        if not lat or not lon:
            if location:
                return None
            return None

        connector = aiohttp.TCPConnector(ssl=False)
        url = "https://api.open-meteo.com/v1/forecast"

        # Get current time and calculate 3 hours from now
        now = datetime.datetime.now()
        target_time = now + datetime.timedelta(hours=3)

        params = {
            "latitude": lat,
            "longitude": lon,
            "hourly": "temperature_2m,weather_code,wind_speed_10m,wind_direction_10m,cloud_cover,uv_index",
            "daily": "weather_code,temperature_2m_max,temperature_2m_min,wind_speed_10m_max,wind_direction_10m_dominant,sunrise,sunset,uv_index_max,daylight_duration",
            "timezone": "auto",
            "forecast_days": 2
        }

        async with aiohttp.ClientSession(connector=connector) as ext_session:
            async with ext_session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    hourly = data.get("hourly", {})
                    daily = data.get("daily", {})

                    # Weather code mapping
                    weather_code_map = {
                        0: "Clear", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
                        45: "Foggy", 48: "Depositing rime fog", 51: "Light drizzle", 53: "Moderate drizzle",
                        61: "Slight rain", 63: "Moderate rain", 65: "Heavy rain",
                        71: "Slight snow", 73: "Moderate snow", 75: "Heavy snow",
                        80: "Slight rain showers", 81: "Moderate rain showers", 82: "Violent rain showers",
                        95: "Thunderstorm", 96: "Thunderstorm with hail", 99: "Thunderstorm with heavy hail"
                    }

                    # Wind direction mapping
                    wind_dir_map = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
                                  "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]

                    # Get 3-hour forecast
                    forecast_3h_msg = "3h forecast unavailable"
                    times = hourly.get("time", [])
                    temps = hourly.get("temperature_2m", [])
                    codes = hourly.get("weather_code", [])
                    wind_speeds = hourly.get("wind_speed_10m", [])
                    wind_dirs = hourly.get("wind_direction_10m", [])
                    cloud_covers = hourly.get("cloud_cover", [])
                    uv_indices = hourly.get("uv_index", [])

                    if times and temps and codes:
                        # Find current time index, then use index + 3 for 3-hour forecast
                        # This is more reliable than trying to match exact times
                        current_idx = None
                        best_current_diff = 999
                        
                        # First, try to find the current hour in the times array
                        for i, time_str in enumerate(times[:48]):  # Check first 48 hours to be safe
                            try:
                                time_obj = datetime.datetime.fromisoformat(time_str.replace("Z", "+00:00"))
                                # Make both timezone-aware or both naive for comparison
                                if time_obj.tzinfo is not None:
                                    # Remove timezone for comparison (assume API times are in local timezone)
                                    time_obj = time_obj.replace(tzinfo=None)
                                
                                diff_hours = abs((time_obj - now).total_seconds() / 3600)
                                # Prefer current hour or near future (within 2 hours)
                                if diff_hours < best_current_diff and diff_hours <= 2:
                                    best_current_diff = diff_hours
                                    current_idx = i
                            except Exception as parse_error:
                                continue
                        
                        # If we found current hour, use index + 3
                        if current_idx is not None:
                            target_idx = current_idx + 3
                            if target_idx < len(times) and target_idx < len(temps) and target_idx < len(codes):
                                temp = temps[target_idx]
                                code = codes[target_idx]
                                condition = weather_code_map.get(code, "Unknown")
                                wind_speed = wind_speeds[target_idx] if target_idx < len(wind_speeds) else "?"
                                wind_dir_deg = wind_dirs[target_idx] if target_idx < len(wind_dirs) else 0
                                wind_dir = wind_dir_map[int((wind_dir_deg + 11.25) / 22.5) % 16] if wind_dir_deg else ""
                                cloud_cover = cloud_covers[target_idx] if target_idx < len(cloud_covers) and cloud_covers[target_idx] is not None else None
                                uv_index = uv_indices[target_idx] if target_idx < len(uv_indices) and uv_indices[target_idx] is not None else None
                                
                                # Get the actual time from the forecast
                                try:
                                    target_time_obj = datetime.datetime.fromisoformat(times[target_idx].replace("Z", "+00:00"))
                                    if target_time_obj.tzinfo is not None:
                                        target_time_obj = target_time_obj.replace(tzinfo=None)
                                    target_time_str = target_time_obj.strftime("%H:00")
                                except:
                                    target_time_str = target_time.strftime("%H:00")
                                
                                # Build message with solar info and emojis
                                parts = [f"⏰ In 3h ({target_time_str}): 🌡️ {temp}°C, {condition}"]
                                if wind_dir:
                                    parts.append(f"💨 {wind_speed}km/h {wind_dir}")
                                else:
                                    parts.append(f"💨 {wind_speed}km/h")
                                if cloud_cover is not None:
                                    parts.append(f"| ☁️ {int(cloud_cover)}%")
                                if uv_index is not None:
                                    parts.append(f"| ☀️ UV {uv_index:.1f}")
                                forecast_3h_msg = " ".join(parts)
                        
                        # Fallback: if we couldn't find current hour, try the old method
                        if forecast_3h_msg == "3h forecast unavailable":
                            target_hour_str = target_time.strftime("%Y-%m-%dT%H:00")
                            best_idx = None
                            best_diff = 999

                            for i, time_str in enumerate(times[:24]):  # Check first 24 hours
                                try:
                                    time_obj = datetime.datetime.fromisoformat(time_str.replace("Z", "+00:00"))
                                    # Remove timezone for comparison
                                    if time_obj.tzinfo is not None:
                                        time_obj = time_obj.replace(tzinfo=None)
                                    
                                    diff_hours = abs((time_obj - target_time).total_seconds() / 3600)
                                    if diff_hours < best_diff:
                                        best_diff = diff_hours
                                        best_idx = i
                                except:
                                    continue

                            if best_idx is not None and best_diff <= 4:  # Within 4 hours acceptable
                                temp = temps[best_idx]
                                code = codes[best_idx]
                                condition = weather_code_map.get(code, "Unknown")
                                wind_speed = wind_speeds[best_idx] if best_idx < len(wind_speeds) else "?"
                                wind_dir_deg = wind_dirs[best_idx] if best_idx < len(wind_dirs) else 0
                                wind_dir = wind_dir_map[int((wind_dir_deg + 11.25) / 22.5) % 16] if wind_dir_deg else ""
                                cloud_cover = cloud_covers[best_idx] if best_idx < len(cloud_covers) and cloud_covers[best_idx] is not None else None
                                uv_index = uv_indices[best_idx] if best_idx < len(uv_indices) and uv_indices[best_idx] is not None else None

                                target_time_str = target_time.strftime("%H:00")
                                # Build message with solar info and emojis
                                parts = [f"⏰ In 3h ({target_time_str}): 🌡️ {temp}°C, {condition}"]
                                if wind_dir:
                                    parts.append(f"💨 {wind_speed}km/h {wind_dir}")
                                else:
                                    parts.append(f"💨 {wind_speed}km/h")
                                if cloud_cover is not None:
                                    parts.append(f"| ☁️ {int(cloud_cover)}%")
                                if uv_index is not None:
                                    parts.append(f"| ☀️ UV {uv_index:.1f}")
                                forecast_3h_msg = " ".join(parts)

                    # Get tomorrow's forecast
                    forecast_tomorrow_msg = "Tomorrow forecast unavailable"
                    daily_times = daily.get("time", [])
                    daily_codes = daily.get("weather_code", [])
                    daily_temp_max = daily.get("temperature_2m_max", [])
                    daily_temp_min = daily.get("temperature_2m_min", [])
                    daily_wind_speed = daily.get("wind_speed_10m_max", [])
                    daily_wind_dir = daily.get("wind_direction_10m_dominant", [])
                    daily_uv_max = daily.get("uv_index_max", [])
                    daily_sunrise = daily.get("sunrise", [])
                    daily_sunset = daily.get("sunset", [])
                    daily_daylight = daily.get("daylight_duration", [])

                    if len(daily_times) > 1:
                        # Tomorrow is index 1 (today is 0)
                        tomorrow_code = daily_codes[1] if len(daily_codes) > 1 else daily_codes[0]
                        tomorrow_max = daily_temp_max[1] if len(daily_temp_max) > 1 else daily_temp_max[0]
                        tomorrow_min = daily_temp_min[1] if len(daily_temp_min) > 1 else daily_temp_min[0]
                        tomorrow_wind = daily_wind_speed[1] if len(daily_wind_speed) > 1 else daily_wind_speed[0]
                        tomorrow_wind_dir_deg = daily_wind_dir[1] if len(daily_wind_dir) > 1 else daily_wind_dir[0]
                        tomorrow_uv = daily_uv_max[1] if len(daily_uv_max) > 1 and daily_uv_max[1] is not None else None
                        tomorrow_sunrise = daily_sunrise[1] if len(daily_sunrise) > 1 else None
                        tomorrow_sunset = daily_sunset[1] if len(daily_sunset) > 1 else None
                        tomorrow_daylight = daily_daylight[1] if len(daily_daylight) > 1 and daily_daylight[1] is not None else None

                        condition_tomorrow = weather_code_map.get(tomorrow_code, "Unknown")
                        wind_dir = wind_dir_map[int((tomorrow_wind_dir_deg + 11.25) / 22.5) % 16] if tomorrow_wind_dir_deg else ""

                        # Build tomorrow's forecast with solar info and emojis
                        parts = [f"📅 Tomorrow: 🌡️ {tomorrow_min}°C to {tomorrow_max}°C, {condition_tomorrow}"]
                        if wind_dir:
                            parts.append(f"💨 {tomorrow_wind}km/h {wind_dir}")
                        else:
                            parts.append(f"💨 {tomorrow_wind}km/h")
                        if tomorrow_sunrise and tomorrow_sunset:
                            try:
                                sunrise_str = tomorrow_sunrise.split("T")[1][:5] if "T" in tomorrow_sunrise else tomorrow_sunrise[:5]
                                sunset_str = tomorrow_sunset.split("T")[1][:5] if "T" in tomorrow_sunset else tomorrow_sunset[:5]
                                parts.append(f"| 🌅 {sunrise_str} 🌇 {sunset_str}")
                            except:
                                pass
                        if tomorrow_uv is not None:
                            parts.append(f"| ☀️ UV {tomorrow_uv:.1f}")
                        if tomorrow_daylight is not None:
                            # Convert seconds to hours
                            daylight_hours = tomorrow_daylight / 3600
                            parts.append(f"| ☀️ {daylight_hours:.1f}h daylight")
                        forecast_tomorrow_msg = " ".join(parts)

                    # Warnings - Open-Meteo doesn't have warnings, so use placeholder
                    warnings_msg = "No active warnings or watches"

                    return {
                        "forecast_3h": forecast_3h_msg,
                        "forecast_tomorrow": forecast_tomorrow_msg,
                        "warnings": warnings_msg
                    }

    except asyncio.TimeoutError:
        print(f"[DEBUG] Open-Meteo forecast timeout")
        return None
    except Exception as e:
        print(f"[DEBUG] Open-Meteo forecast error: {e}")
        return None

    return None

async def get_forecast_data(session: aiohttp.ClientSession, location: str = ""):
    """
    Fetch forecast data using Open-Meteo first, fallback to wttr.in.
    Returns a dict with forecast_3h (3 hours from now), forecast_tomorrow, and warnings.
    """
    import datetime

    # Try Open-Meteo first
    result = await get_forecast_data_openmeteo(session, location)
    if result:
        return result

    # Fallback to wttr.in
    connector = None
    try:
        connector = aiohttp.TCPConnector(ssl=False)
        url = "https://wttr.in/"
        if location:
            url = f"https://wttr.in/{urllib.parse.quote(location)}"

        headers = {"User-Agent": "curl/7.68.0"}

        async with aiohttp.ClientSession(connector=connector) as ext_session:
            params_json = {"format": "j1"}
            async with ext_session.get(url, params=params_json, headers=headers, timeout=aiohttp.ClientTimeout(total=15)) as resp:
                if resp.status == 200:
                    try:
                        data = await resp.json()
                    except Exception as json_error:
                        print(f"[DEBUG] Forecast JSON parse error: {json_error}")
                        return {"error": "unknown"}

                    try:
                        # Extract current weather
                        current = data.get("current_condition", [{}])[0]
                        location_name = data.get("nearest_area", [{}])[0].get("areaName", [{}])[0].get("value", "Unknown")
                        current_temp = current.get("temp_C", "?")
                        current_condition = current.get("weatherDesc", [{}])[0].get("value", "Unknown")
                        current_wind_kmh = current.get("windspeedKmph", "?")
                        current_wind_dir = current.get("winddir16Point", "")
                        current_humidity = current.get("humidity", "?")

                        # Get local time - extract from current observation time or calculate from hourly forecasts
                        local_time_str = "Unknown"
                        current_hour = None
                        current_minute = None

                        try:
                            # Try to get observation time from current condition
                            obs_time = current.get("localObsDateTime", "") or current.get("observation_time", "")
                            if obs_time:
                                # Format varies: "2024-01-15 06:00 PM", "06:00 PM", etc.
                                try:
                                    # Try parsing various formats
                                    parts = obs_time.split()
                                    if len(parts) >= 2:
                                        time_part = parts[-2] + " " + parts[-1]  # "06:00 PM"
                                        dt = datetime.datetime.strptime(time_part, "%I:%M %p")
                                        local_time_str = dt.strftime("%H:%M")
                                        current_hour = dt.hour
                                        current_minute = dt.minute
                                except:
                                    try:
                                        # Try 24-hour format
                                        if ":" in obs_time:
                                            time_part = obs_time.split()[-1].split(":")[:2]
                                            if len(time_part) == 2:
                                                current_hour = int(time_part[0])
                                                current_minute = int(time_part[1])
                                                local_time_str = f"{current_hour:02d}:{current_minute:02d}"
                                    except:
                                        pass

                            # If that didn't work, estimate from hourly forecast array
                            if local_time_str == "Unknown":
                                hourly_data = data.get("weather", [{}])[0].get("hourly", [])
                                if hourly_data:
                                    # Try first few entries to find current hour
                                    for hour_data in hourly_data[:4]:
                                        hour_time = hour_data.get("time", "0")
                                        try:
                                            time_str = str(hour_time).strip()
                                            time_num = int(time_str)
                                            # wttr.in time format: "300" = 3:00, "1300" = 13:00, etc.
                                            hour_num = time_num // 100
                                            minute_num = time_num % 100
                                            # This is the forecast hour, estimate current as slightly before
                                            current_hour = hour_num
                                            current_minute = 0
                                            local_time_str = f"{current_hour:02d}:{current_minute:02d}"
                                            break
                                        except:
                                            continue

                            # Last fallback: use system time
                            if local_time_str == "Unknown":
                                now = datetime.datetime.now()
                                current_hour = now.hour
                                current_minute = now.minute
                                local_time_str = now.strftime("%H:%M")
                        except Exception as time_error:
                            print(f"[DEBUG] Local time extraction error: {time_error}")
                            # Fallback: use current system time
                            now = datetime.datetime.now()
                            current_hour = now.hour
                            current_minute = now.minute
                            local_time_str = now.strftime("%H:%M")

                        # Extract 3 hours from now - find current hour index, then use index + 3
                        hourly_data = data.get("weather", [{}])[0].get("hourly", [])
                        forecast_3h_msg = ""

                        if hourly_data and current_hour is not None:
                            try:
                                # First, find the index of the current hour (or closest to it) in the hourly array
                                current_hour_idx = None
                                best_current_diff = 999
                                
                                for idx, hour_data in enumerate(hourly_data):
                                    hour_time = hour_data.get("time", "0")
                                    try:
                                        time_str = str(hour_time).strip()
                                        time_num = int(time_str)
                                        # wttr.in format: "300" = 03:00, "1300" = 13:00
                                        forecast_hour = time_num // 100
                                        
                                        # Calculate difference from current hour (handling day wrap-around)
                                        diff_forward = (forecast_hour - current_hour) % 24
                                        diff_backward = (current_hour - forecast_hour) % 24
                                        diff = min(diff_forward, diff_backward)
                                        
                                        # Prefer hours that are current or in the future (not too far in the past)
                                        if diff_forward <= diff_backward or diff <= 1:
                                            if diff < best_current_diff:
                                                best_current_diff = diff
                                                current_hour_idx = idx
                                    except:
                                        continue
                                
                                # If we found the current hour, use index + 3 for 3-hour forecast
                                if current_hour_idx is not None:
                                    target_idx = current_hour_idx + 3
                                    
                                    # Check if we need to look in tomorrow's hourly data
                                    if target_idx >= len(hourly_data):
                                        # Try tomorrow's hourly data
                                        weather_days = data.get("weather", [])
                                        if len(weather_days) > 1:
                                            tomorrow_hourly = weather_days[1].get("hourly", [])
                                            if tomorrow_hourly:
                                                # Calculate how many hours into tomorrow we need
                                                hours_into_tomorrow = target_idx - len(hourly_data)
                                                if hours_into_tomorrow < len(tomorrow_hourly):
                                                    hour_3h_data = tomorrow_hourly[hours_into_tomorrow]
                                                    hour_time = hour_3h_data.get("time", "0")
                                                    try:
                                                        time_str = str(hour_time).strip()
                                                        time_num = int(time_str)
                                                        hour_num = time_num // 100
                                                        target_time_3h = f"{hour_num:02d}:00"
                                                    except:
                                                        target_time_3h = "~3h"
                                                    
                                                    temp_3h = hour_3h_data.get("tempC", "?")
                                                    condition_3h = hour_3h_data.get("weatherDesc", [{}])[0].get("value", "Unknown")
                                                    wind_3h_kmh = hour_3h_data.get("windspeedKmph", "?")
                                                    wind_3h_dir = hour_3h_data.get("winddir16Point", "")
                                                    
                                                    forecast_3h_msg = f"3h from now ({target_time_3h}): {temp_3h}°C {condition_3h} Wind: {wind_3h_kmh}km/h {wind_3h_dir}"
                                                else:
                                                    forecast_3h_msg = "3h forecast unavailable"
                                            else:
                                                forecast_3h_msg = "3h forecast unavailable"
                                        else:
                                            forecast_3h_msg = "3h forecast unavailable"
                                    else:
                                        # Use today's hourly data
                                        hour_3h_data = hourly_data[target_idx]
                                        hour_time = hour_3h_data.get("time", "0")
                                        try:
                                            time_str = str(hour_time).strip()
                                            time_num = int(time_str)
                                            hour_num = time_num // 100
                                            target_time_3h = f"{hour_num:02d}:00"
                                        except:
                                            target_time_3h = "~3h"
                                        
                                        temp_3h = hour_3h_data.get("tempC", "?")
                                        condition_3h = hour_3h_data.get("weatherDesc", [{}])[0].get("value", "Unknown")
                                        wind_3h_kmh = hour_3h_data.get("windspeedKmph", "?")
                                        wind_3h_dir = hour_3h_data.get("winddir16Point", "")
                                        
                                        forecast_3h_msg = f"3h from now ({target_time_3h}): {temp_3h}°C {condition_3h} Wind: {wind_3h_kmh}km/h {wind_3h_dir}"
                                else:
                                    # Fallback: if we can't find current hour, try to use index 3
                                    # But first try to find any hour close to current
                                    if len(hourly_data) > 3:
                                        hour_3h_data = hourly_data[3]
                                        hour_time = hour_3h_data.get("time", "0")
                                        try:
                                            time_str = str(hour_time).strip()
                                            time_num = int(time_str)
                                            hour_num = time_num // 100
                                            target_time_3h = f"{hour_num:02d}:00"
                                        except:
                                            target_time_3h = "~3h"
                                        
                                        temp_3h = hour_3h_data.get("tempC", "?")
                                        condition_3h = hour_3h_data.get("weatherDesc", [{}])[0].get("value", "Unknown")
                                        wind_3h_kmh = hour_3h_data.get("windspeedKmph", "?")
                                        wind_3h_dir = hour_3h_data.get("winddir16Point", "")
                                        
                                        forecast_3h_msg = f"3h from now ({target_time_3h}): {temp_3h}°C {condition_3h} Wind: {wind_3h_kmh}km/h {wind_3h_dir}"
                                    else:
                                        forecast_3h_msg = "3h forecast unavailable"
                            except Exception as calc_error:
                                print(f"[DEBUG] Forecast time calc error: {calc_error}")
                                import traceback
                                traceback.print_exc()
                                # Fallback: use index 3 if available
                                if len(hourly_data) > 3:
                                    hour_3h_data = hourly_data[3]
                                    temp_3h = hour_3h_data.get("tempC", "?")
                                    condition_3h = hour_3h_data.get("weatherDesc", [{}])[0].get("value", "Unknown")
                                    wind_3h_kmh = hour_3h_data.get("windspeedKmph", "?")
                                    wind_3h_dir = hour_3h_data.get("winddir16Point", "")
                                    forecast_3h_msg = f"3h from now: {temp_3h}°C {condition_3h} Wind: {wind_3h_kmh}km/h {wind_3h_dir}"
                                else:
                                    forecast_3h_msg = "3h forecast unavailable"
                        else:
                            forecast_3h_msg = "3h forecast unavailable"

                        # Extract warnings/alerts
                        warnings_msg = ""
                        alerts = data.get("alerts", {})
                        if alerts:
                            alert_list = alerts.get("alert", [])
                            if alert_list and isinstance(alert_list, list):
                                alert_texts = []
                                for alert in alert_list[:2]:  # Max 2 alerts
                                    if isinstance(alert, dict):
                                        headline = alert.get("headline", "")
                                        desc = alert.get("desc", "")
                                        severity = alert.get("severity", "")
                                        if headline:
                                            alert_texts.append(f"{severity}: {headline[:80]}")
                                        elif desc:
                                            alert_texts.append(f"{desc[:80]}")

                                if alert_texts:
                                    warnings_msg = " | ".join(alert_texts)

                        if not warnings_msg:
                            warnings_msg = "No active warnings or watches"

                        # Extract tomorrow's forecast (weather[1] is tomorrow)
                        forecast_tomorrow_msg = ""
                        weather_days = data.get("weather", [])
                        if len(weather_days) > 1:
                            tomorrow = weather_days[1]
                            try:
                                max_temp = tomorrow.get("maxtempC", "?")
                                min_temp = tomorrow.get("mintempC", "?")
                                # Get average conditions from hourly data or daily summary
                                tomorrow_hourly = tomorrow.get("hourly", [])

                                # Try to get a representative condition from midday hours
                                condition_tomorrow = "Unknown"
                                wind_tomorrow_kmh = "?"
                                wind_tomorrow_dir = ""

                                if tomorrow_hourly:
                                    # Use a midday hour (around index 4-6, which is usually 12:00-14:00)
                                    midday_idx = min(5, len(tomorrow_hourly) - 1)
                                    midday_hour = tomorrow_hourly[midday_idx]
                                    condition_tomorrow = midday_hour.get("weatherDesc", [{}])[0].get("value", "Unknown")
                                    wind_tomorrow_kmh = midday_hour.get("windspeedKmph", "?")
                                    wind_tomorrow_dir = midday_hour.get("winddir16Point", "")

                                # Format tomorrow's forecast
                                forecast_tomorrow_msg = f"Tomorrow: {min_temp}°C to {max_temp}°C {condition_tomorrow}"
                                if wind_tomorrow_dir:
                                    forecast_tomorrow_msg += f" Wind: {wind_tomorrow_kmh}km/h {wind_tomorrow_dir}"
                                else:
                                    forecast_tomorrow_msg += f" Wind: {wind_tomorrow_kmh}km/h"
                            except Exception as tomorrow_error:
                                print(f"[DEBUG] Tomorrow forecast extraction error: {tomorrow_error}")
                                forecast_tomorrow_msg = "Tomorrow forecast unavailable"
                        else:
                            forecast_tomorrow_msg = "Tomorrow forecast unavailable"

                        return {
                            "forecast_3h": forecast_3h_msg,
                            "forecast_tomorrow": forecast_tomorrow_msg,
                            "warnings": warnings_msg
                        }
                    except Exception as data_error:
                        print(f"[DEBUG] Forecast data extraction error: {data_error}")
                        import traceback
                        traceback.print_exc()
                        return {"error": "unknown"}

                return {"error": "Forecast data unavailable (HTTP error)"}
    except asyncio.TimeoutError:
        print(f"[DEBUG] Forecast timeout error")
        return {"error": "timeout"}
    except aiohttp.ClientConnectorError as e:
        error_msg = str(e)
        print(f"[DEBUG] Forecast connection error: {error_msg}")
        if "timeout" in error_msg.lower() or "timed out" in error_msg.lower():
            return {"error": "timeout"}
        return {"error": "connection"}
    except Exception as e:
        print(f"[DEBUG] Forecast data fetch error: {e}")
        return {"error": "unknown"}

async def get_sunshine_openmeteo(session: aiohttp.ClientSession, location: str = "") -> str:
    """
    Fetch solar panel relevant information using Open-Meteo solar API.
    Returns sun direction (azimuth), elevation, sunrise/sunset times, and cloud cover.
    """
    import datetime
    import math

    try:
        # Get coordinates
        lat, lon = await geocode_location(session, location)
        if not lat or not lon:
            if location:
                return None
            return None

        connector = aiohttp.TCPConnector(ssl=False)
        url = "https://api.open-meteo.com/v1/forecast"

        # Get solar data and current conditions
        params = {
            "latitude": lat,
            "longitude": lon,
            "hourly": "cloud_cover,uv_index",
            "daily": "sunrise,sunset,daylight_duration,uv_index_max",
            "current": "cloud_cover,uv_index",
            "timezone": "auto"
        }

        async with aiohttp.ClientSession(connector=connector) as ext_session:
            async with ext_session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    daily = data.get("daily", {})
                    current = data.get("current", {})

                    # Get location name from geocoding result
                    location_name = location if location else "Location"

                    # Get sunrise/sunset times and daylight duration
                    sunrise_times = daily.get("sunrise", [])
                    sunset_times = daily.get("sunset", [])
                    daylight_durations = daily.get("daylight_duration", [])
                    uv_max_daily = daily.get("uv_index_max", [])

                    # Get current conditions
                    cloud_cover = current.get("cloud_cover")
                    uv_index = current.get("uv_index")

                    # Build readable result with maximum info
                    parts = []

                    # Location (shortened if needed)
                    if len(location_name) > 12:
                        parts.append(location_name[:10] + ":")
                    else:
                        parts.append(f"{location_name}:")

                    # Sunrise/Sunset (more readable with emojis)
                    if sunrise_times and sunset_times:
                        try:
                            sunrise_str = sunrise_times[0].split("T")[1][:5] if "T" in sunrise_times[0] else sunrise_times[0][:5]
                            sunset_str = sunset_times[0].split("T")[1][:5] if "T" in sunset_times[0] else sunset_times[0][:5]
                            parts.append(f"🌅 {sunrise_str}, 🌇 {sunset_str}")
                        except:
                            pass

                    # Daylight duration (more readable)
                    if daylight_durations and len(daylight_durations) > 0:
                        try:
                            daylight_sec = daylight_durations[0]
                            daylight_hours = daylight_sec / 3600
                            parts.append(f"({daylight_hours:.1f}h daylight)")
                        except:
                            pass

                    # Calculate current sun position
                    try:
                        now = datetime.datetime.now(datetime.timezone.utc)
                        day_of_year = now.timetuple().tm_yday

                        # Solar declination
                        declination_rad = math.radians(23.45) * math.sin(math.radians(360 * (284 + day_of_year) / 365))

                        # Local solar time
                        hour = now.hour + now.minute / 60.0
                        time_offset = lon / 15.0
                        local_solar_time = hour + time_offset
                        hour_angle_deg = 15 * (local_solar_time - 12)
                        hour_angle_rad = math.radians(hour_angle_deg)

                        # Solar elevation
                        lat_rad = math.radians(lat)
                        sin_elevation = (
                            math.sin(declination_rad) * math.sin(lat_rad) +
                            math.cos(declination_rad) * math.cos(lat_rad) * math.cos(hour_angle_rad)
                        )
                        elevation_rad = math.asin(max(-1, min(1, sin_elevation)))
                        elevation_deg = math.degrees(elevation_rad)

                        # Solar azimuth
                        if elevation_deg > 0:
                            sin_azimuth = -math.sin(hour_angle_rad) * math.cos(declination_rad) / math.cos(elevation_rad)
                            cos_azimuth = (
                                (math.sin(declination_rad) - math.sin(elevation_rad) * math.sin(lat_rad)) /
                                (math.cos(elevation_rad) * math.cos(lat_rad))
                            )
                            sin_azimuth = max(-1, min(1, sin_azimuth))
                            cos_azimuth = max(-1, min(1, cos_azimuth))
                            azimuth_rad = math.atan2(sin_azimuth, cos_azimuth)
                            azimuth_deg = math.degrees(azimuth_rad)
                            azimuth_deg = (azimuth_deg + 180) % 360

                            # Convert to cardinal direction
                            directions = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
                                        "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
                            dir_idx = int((azimuth_deg + 11.25) / 22.5) % 16
                            direction = directions[dir_idx]

                            # More readable sun position with emoji
                            parts.append(f"| ☀️ Sun now: {elevation_deg:.0f}° @{direction}")
                        else:
                            parts.append("| ☀️ Sun: Below horizon")
                    except Exception as calc_error:
                        print(f"[DEBUG] Open-Meteo sunshine calc error: {calc_error}")
                        pass

                    # Cloud cover (more readable with emoji)
                    if cloud_cover is not None:
                        parts.append(f"| ☁️ Clouds: {int(cloud_cover)}%")

                    # UV index (current and max) with emoji
                    if uv_index is not None:
                        parts.append(f"| ☀️ UV: {uv_index:.1f}")
                    elif uv_max_daily and len(uv_max_daily) > 0 and uv_max_daily[0] is not None:
                        parts.append(f"| ☀️ UV max: {uv_max_daily[0]:.1f}")

                    result = " ".join(parts)

                    if len(result) <= MESHCORE_MSG_LIMIT:
                        return result.strip()
                    return smart_truncate(result.strip(), MESHCORE_MSG_LIMIT)

    except asyncio.TimeoutError:
        print(f"[DEBUG] Open-Meteo sunshine timeout")
        return None
    except Exception as e:
        print(f"[DEBUG] Open-Meteo sunshine error: {e}")
        return None

    return None

async def get_sunshine(session: aiohttp.ClientSession, location: str = "") -> str:
    """
    Fetch solar panel relevant information using Open-Meteo first, fallback to wttr.in.
    Returns sun direction (azimuth), elevation, sunrise/sunset times, cloud cover, and UV index.
    """
    import datetime
    import math

    # Try Open-Meteo first
    result = await get_sunshine_openmeteo(session, location)
    if result:
        return result

    # Fallback to wttr.in
    connector = None
    try:
        connector = aiohttp.TCPConnector(ssl=False)
        url = "https://wttr.in/"
        if location:
            url = f"https://wttr.in/{urllib.parse.quote(location)}"

        headers = {"User-Agent": "curl/7.68.0"}

        async with aiohttp.ClientSession(connector=connector) as ext_session:
            # Get JSON format for sun data
            params_json = {"format": "j1"}
            async with ext_session.get(url, params=params_json, headers=headers, timeout=aiohttp.ClientTimeout(total=15)) as resp:
                if resp.status == 200:
                    try:
                        data = await resp.json()

                        # Extract location
                        location_name = data.get("nearest_area", [{}])[0].get("areaName", [{}])[0].get("value", "Unknown")
                        astronomy = data.get("weather", [{}])[0].get("astronomy", [{}])[0]
                        current = data.get("current_condition", [{}])[0]

                        # Get sunrise and sunset times
                        sunrise = astronomy.get("sunrise", "?")
                        sunset = astronomy.get("sunset", "?")

                        # Get location coordinates
                        latitude = data.get("nearest_area", [{}])[0].get("latitude", "")
                        longitude = data.get("nearest_area", [{}])[0].get("longitude", "")

                        # Get cloud cover and UV index
                        cloud_cover = current.get("cloudcover", "?")
                        uv_index = current.get("uvIndex", "")
                        visibility = current.get("visibility", "")

                        # Build readable solar panel info
                        parts = []

                        # Location (shortened if needed)
                        if len(location_name) > 12:
                            parts.append(location_name[:10] + ":")
                        else:
                            parts.append(f"{location_name}:")

                        # Sunrise/Sunset (more readable with emojis)
                        if sunrise and sunset and sunrise != "?" and sunset != "?":
                            parts.append(f"🌅 {sunrise}, 🌇 {sunset}")

                        # Calculate approximate sun position if we have coordinates
                        if latitude and longitude:
                            try:
                                lat = float(latitude)
                                lon = float(longitude)
                                now = datetime.datetime.now(datetime.timezone.utc)
                                day_of_year = now.timetuple().tm_yday

                                # Solar declination
                                declination_rad = math.radians(23.45) * math.sin(math.radians(360 * (284 + day_of_year) / 365))

                                # Local solar time
                                hour = now.hour + now.minute / 60.0
                                time_offset = lon / 15.0
                                local_solar_time = hour + time_offset
                                hour_angle_deg = 15 * (local_solar_time - 12)
                                hour_angle_rad = math.radians(hour_angle_deg)

                                # Solar elevation
                                lat_rad = math.radians(lat)
                                sin_elevation = (
                                    math.sin(declination_rad) * math.sin(lat_rad) +
                                    math.cos(declination_rad) * math.cos(lat_rad) * math.cos(hour_angle_rad)
                                )
                                elevation_rad = math.asin(max(-1, min(1, sin_elevation)))
                                elevation_deg = math.degrees(elevation_rad)

                                # Solar azimuth
                                if elevation_deg > 0:
                                    sin_azimuth = -math.sin(hour_angle_rad) * math.cos(declination_rad) / math.cos(elevation_rad)
                                    cos_azimuth = (
                                        (math.sin(declination_rad) - math.sin(elevation_rad) * math.sin(lat_rad)) /
                                        (math.cos(elevation_rad) * math.cos(lat_rad))
                                    )
                                    sin_azimuth = max(-1, min(1, sin_azimuth))
                                    cos_azimuth = max(-1, min(1, cos_azimuth))
                                    azimuth_rad = math.atan2(sin_azimuth, cos_azimuth)
                                    azimuth_deg = math.degrees(azimuth_rad)
                                    azimuth_deg = (azimuth_deg + 180) % 360

                                    # Convert to cardinal direction
                                    directions = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
                                                "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
                                    dir_idx = int((azimuth_deg + 11.25) / 22.5) % 16
                                    direction = directions[dir_idx]

                                    # More readable sun position with emoji
                                    parts.append(f"| ☀️ Sun now: {elevation_deg:.0f}° @{direction}")
                                else:
                                    parts.append("| ☀️ Sun: Below horizon")
                            except (ValueError, TypeError, AttributeError, ZeroDivisionError) as calc_error:
                                print(f"[DEBUG] Sunshine calc error: {calc_error}")
                                pass

                        # Cloud cover (more readable with emoji)
                        if cloud_cover != "?":
                            parts.append(f"| ☁️ Clouds: {cloud_cover}%")

                        # UV index with emoji
                        if uv_index:
                            parts.append(f"| ☀️ UV: {uv_index}")

                        result = " ".join(parts)

                        # Ensure it fits within limit
                        if len(result) <= MESHCORE_MSG_LIMIT:
                            return result.strip()
                        return smart_truncate(result.strip(), MESHCORE_MSG_LIMIT)

                    except Exception as json_error:
                        print(f"[DEBUG] Sunshine JSON parse failed: {json_error}")
                        pass

            # Fallback: Use text format for sunrise/sunset
            async with aiohttp.ClientSession(connector=connector) as ext_session:
                custom_format = "%l:+Sunrise:%S+Sunset:%s+Clouds:%c+UV:%u"
                params = {"format": custom_format}

                async with ext_session.get(url, params=params, headers=headers, timeout=aiohttp.ClientTimeout(total=15)) as resp:
                    if resp.status == 200:
                        text = (await resp.text()).strip()
                        if text and len(text) > 5:
                            text = text.replace("+", " ").replace("  ", " ").strip()
                            text = " ".join(text.split())
                            if len(text) <= MESHCORE_MSG_LIMIT:
                                return text
                            return smart_truncate(text, MESHCORE_MSG_LIMIT)

            return "Sunshine data unavailable"
    except asyncio.TimeoutError:
        return "Sunshine: timeout"
    except aiohttp.ClientConnectorError as e:
        error_msg = str(e)
        if "SSL" in error_msg or "certificate" in error_msg.lower():
            return "Sunshine: SSL error (check network)"
        error_detail = error_msg[:60] if len(error_msg) > 60 else error_msg
        return f"Sunshine: connection failed ({error_detail})"
    except Exception as e:
        return f"Sunshine error: {type(e).__name__}: {str(e)[:50]}"

def detect_weather_intent(query: str):
    """
    Detect if query is asking about weather.
    Returns (is_weather_query, location).
    """
    lower = query.lower()
    weather_keywords = ["weather", "temperature", "temp", "forecast", "raining", "rain", "snow", "sunny", "cloudy"]

    if any(kw in lower for kw in weather_keywords):
        # Try to extract location
        # Simple: look for "in [location]" or "for [location]" or just location at end
        location = ""
        for pattern in [" in ", " for ", " at "]:
            idx = lower.find(pattern)
            if idx != -1:
                after = query[idx + len(pattern):].strip()
                # Remove trailing punctuation and question words
                # Stop at common question words or punctuation
                question_words = ["currently", "now", "today", "right now", "at the moment"]
                words = after.split()
                location_words = []
                for word in words:
                    # Stop at punctuation marks
                    if any(punct in word for punct in [".", "?", "!", ","]):
                        # Extract word before punctuation
                        clean_word = word.rstrip(".,?!")
                        if clean_word:
                            location_words.append(clean_word)
                        break
                    # Stop at question words
                    if word.lower().rstrip("?") in question_words:
                        break
                    location_words.append(word)
                    # Max 3 words for location
                    if len(location_words) >= 3:
                        break

                if location_words:
                    location = " ".join(location_words)
                break

        # If no location found, check if last few words might be location
        if not location:
            words = query.split()
            if len(words) > 2:
                # Last 1-2 words might be location, but exclude question words
                question_words = ["currently", "now", "today", "right"]
                potential_words = []
                for word in words[-2:]:
                    clean_word = word.rstrip(".,?!").lower()
                    if clean_word not in question_words:
                        potential_words.append(word.rstrip(".,?!"))
                if potential_words:
                    potential = " ".join(potential_words)
                    if len(potential) < 30:  # Reasonable location length
                        location = potential

        return (True, location.strip())
    return (False, "")


# ----------------------------------------
# Help functions
# ----------------------------------------

async def send_help_message(mesh, chan: int, help_text: str):
    """
    Send help text, splitting into multiple messages if needed.
    """
    if len(help_text) <= MESHCORE_MSG_LIMIT:
        # Single message
        await mesh.commands.send_chan_msg(chan, help_text)
    else:
        # Split into chunks
        chunks = list(chunk_for_mesh(help_text))
        total = len(chunks)

        for i, chunk in enumerate(chunks, start=1):
            prefix = f"[{i}/{total}] " if total > 1 else ""
            msg_text = prefix + chunk

            if len(msg_text) > MESHCORE_MSG_LIMIT:
                msg_text = msg_text[:MESHCORE_MSG_LIMIT]

            result = await mesh.commands.send_chan_msg(chan, msg_text)
            if result.type == EventType.ERROR:
                print(f"Error sending help chunk {i}: {result.payload}")
            else:
                print(f"Help chunk {i}/{total} sent on CH{chan}")

            if i < total:
                await asyncio.sleep(CHUNK_DELAY_SECONDS)

def get_command_help(command: str) -> str:
    """
    Get help text for a specific command.
    Returns help text or None if command not found.
    """
    command = command.lower().strip()

    help_texts = {
        "weather": (
            "🌤️ !weather [location]\n"
            "Get current weather conditions.\n"
            "Example: !weather Ottawa\n"
            "Shows: temp, condition, wind, humidity, sunrise/sunset"
        ),
        "forecast": (
            "📅 !forecast [location]\n"
            "Get weather forecast (3 messages).\n"
            "Example: !forecast Toronto\n"
            "Shows: 3h forecast, tomorrow's forecast, warnings.\n"
            "Includes solar panel info: clouds, UV index, daylight hours"
        ),
        "sunshine": (
            "☀️ !sunshine [location]\n"
            "Get solar panel information.\n"
            "Example: !sunshine Ottawa\n"
            "Shows: sunrise/sunset, daylight hours, current sun position\n"
            "(elevation & direction), cloud cover, UV index"
        ),
        "news": (
            "📰 !news [location] [num]\n"
            "Get news headlines (1-5, default 3).\n"
            "Examples: !news | !news Ottawa | !news Toronto 5\n"
            "For Canada: prioritizes CBC News\n"
            "Otherwise: prioritizes AP/UPI when available\n"
            "Each headline sent as separate message"
        ),
        "warnings": (
            "⚠️ !warn [location]\n"
            "Check active weather warnings/watches/advisories.\n"
            "Examples: !warn | !warn Ottawa | !warn Toronto\n"
            "Supported: Ottawa, Toronto, Vancouver, Montreal, Calgary, etc."
        ),
        "ai": (
            "🤖 !ai [question] or !ai+ [question]\n"
            "Ask the local LLM a question.\n"
            "!ai: Short answer (≤140 chars)\n"
            "!ai+: Longer multi-part answer\n"
            "Example: !ai What is Python?\n"
            "Maintains conversation context per user"
        ),
        "llm": (
            "🤖 !llm [question] or !llm+ [question]\n"
            "Same as !ai - ask the local LLM.\n"
            "!llm: Short answer (≤140 chars)\n"
            "!llm+: Longer multi-part answer"
        ),
        "forgetme": (
            "🧹 !forgetme\n"
            "Clear your conversation history with the LLM.\n"
            "Resets context so the bot forgets prior messages"
        ),
        "stats": (
            "📊 !stats\n"
            "Show full system overview:\n"
            "CPU temp, load, RAM, disk usage, uptime, IP"
        ),
        "temp": "🌡️ !temp - Show CPU temperature",
        "cpu": "⚙️ !cpu - Show CPU load averages (1m, 5m, 15m)",
        "ram": "💾 !ram - Show memory usage",
        "disk": "💿 !disk - Show disk usage",
        "uptime": "⏱️ !uptime - Show system uptime",
        "ip": "🌐 !ip - Show IP address",
        "ping": "🏓 !ping - Check if bot is alive",
        "echo": "📢 !echo [text] - Bot repeats your message (CH2 only)",
    }

    return help_texts.get(command)

# ----------------------------------------
# News functions
# ----------------------------------------

async def get_ap_news(session: aiohttp.ClientSession, num_headlines: int = 3, location: str = "") -> list:
    """
    Fetch news headlines for a location. Tries AP/UPI first, then location-specific sources.
    For Canadian locations, prioritizes CBC News.
    Returns a tuple: (list of headline strings, source label).
    """
    import xml.etree.ElementTree as ET
    import urllib.parse

    try:
        connector = aiohttp.TCPConnector(ssl=False)
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        }

        location_lower = location.lower().strip() if location else ""
        is_canadian = any(city in location_lower for city in ["ottawa", "toronto", "vancouver", "montreal", "calgary",
                                                               "edmonton", "winnipeg", "quebec", "halifax", "victoria",
                                                               "canada", "canadian"])

        # Build RSS feeds list based on location
        rss_feeds = []

        if location:
            # Location-specific news
            location_encoded = urllib.parse.quote(location)

            if is_canadian:
                # Canadian locations: prioritize location-specific searches
                rss_feeds = [
                    # CBC News - search CBC site for location-specific news
                    ("CBC News", f"https://news.google.com/rss/search?q=site:cbc.ca+{location_encoded}&hl=en-US&gl=CA&ceid=CA:en"),
                    # Google News with location (prioritizes Canadian sources)
                    ("Local News", f"https://news.google.com/rss/search?q={location_encoded}&hl=en-US&gl=CA&ceid=CA:en"),
                    # Try AP/UPI with location (may not be available for local news)
                    ("AP News", f"https://news.google.com/rss/search?q=source:Associated+Press+{location_encoded}&hl=en-US&gl=CA&ceid=CA:en"),
                    ("UPI News", f"https://news.google.com/rss/search?q=source:UPI+{location_encoded}&hl=en-US&gl=CA&ceid=CA:en"),
                    # CBC general feeds as fallback
                    ("CBC News", "https://www.cbc.ca/cmlink/rss-topstories"),
                    ("CBC News", "https://www.cbc.ca/cmlink/rss-canada"),
                    # Other fallbacks
                    ("BBC News", "https://feeds.bbci.co.uk/news/rss.xml"),
                    ("CNN Top", "https://rss.cnn.com/rss/edition.rss"),
                ]
            else:
                # Non-Canadian locations: prioritize location-specific searches
                rss_feeds = [
                    # Google News with location (most likely to have local news)
                    ("Local News", f"https://news.google.com/rss/search?q={location_encoded}&hl=en-US&gl=US&ceid=US:en"),
                    # AP/UPI with location
                    ("AP News", f"https://news.google.com/rss/search?q=source:Associated+Press+{location_encoded}&hl=en-US&gl=US&ceid=US:en"),
                    ("UPI News", f"https://news.google.com/rss/search?q=source:UPI+{location_encoded}&hl=en-US&gl=US&ceid=US:en"),
                    # Fallbacks
                    ("AP News Top", "https://news.google.com/rss/search?q=source:Associated+Press&hl=en-US&gl=US&ceid=US:en"),
                    ("BBC News", "https://feeds.bbci.co.uk/news/rss.xml"),
                    ("CNN Top", "https://rss.cnn.com/rss/edition.rss"),
                ]
        else:
            # No location: general news, prioritize AP/UPI
            rss_feeds = [
                ("AP News (via Google)", "https://news.google.com/rss/search?q=source:Associated+Press&hl=en-US&gl=US&ceid=US:en"),
                ("UPI News", "https://news.google.com/rss/search?q=source:UPI&hl=en-US&gl=US&ceid=US:en"),
                ("AP News Top", "https://news.google.com/rss/search?q=Associated+Press&hl=en-US&gl=US&ceid=US:en"),
                ("BBC News", "https://feeds.bbci.co.uk/news/rss.xml"),
                ("CNN Top", "https://rss.cnn.com/rss/edition.rss"),
            ]

        async with aiohttp.ClientSession(connector=connector) as ext_session:
            for feed_name, rss_url in rss_feeds:
                try:
                    async with ext_session.get(rss_url, headers=headers, timeout=aiohttp.ClientTimeout(total=15)) as rss_resp:
                        if rss_resp.status == 200:
                            xml_content = await rss_resp.text()

                            # Check if it's valid RSS/Atom
                            if "<rss" in xml_content.lower() or "<feed" in xml_content.lower() or "<item" in xml_content.lower():
                                try:
                                    root = ET.fromstring(xml_content)

                                    # Try RSS format first
                                    items = root.findall(".//item")
                                    if not items:
                                        # Try Atom format
                                        items = root.findall(".//entry")

                                    if items:
                                        headlines = []
                                        seen = set()

                                        for item in items[:num_headlines * 2]:  # Get more candidates
                                            title_elem = item.find("title")
                                            if title_elem is not None and title_elem.text:
                                                headline = title_elem.text.strip()
                                                # Clean HTML entities
                                                headline = headline.replace("&amp;", "&").replace("&quot;", '"')
                                                headline = headline.replace("&lt;", "<").replace("&gt;", ">")
                                                headline = headline.replace("&#39;", "'").replace("&apos;", "'")
                                                headline = " ".join(headline.split())

                                                # Filter quality headlines
                                                if (len(headline) > 20 and
                                                    len(headline) < 150 and
                                                    headline.lower() not in seen and
                                                    not headline.startswith("http") and
                                                    headline[0].isupper()):
                                                    headlines.append(headline)
                                                    seen.add(headline.lower())
                                                    if len(headlines) >= num_headlines:
                                                        break

                                        if headlines:
                                            # Determine label based on source and location
                                            if "CBC" in feed_name:
                                                label = f"📰 CBC News" + (f" ({location})" if location else "")
                                            elif "Associated" in feed_name or "AP" in feed_name:
                                                label = f"📰 AP News" + (f" ({location})" if location else "")
                                            elif "UPI" in feed_name:
                                                label = f"📰 UPI News" + (f" ({location})" if location else "")
                                            elif "Local" in feed_name:
                                                label = f"📰 News ({location})"
                                            else:
                                                label = f"📰 {feed_name}" + (f" ({location})" if location else "")
                                            return (headlines[:num_headlines], label)

                                except ET.ParseError as parse_err:
                                    print(f"[DEBUG] RSS parse error for {feed_name}: {parse_err}")
                                    continue
                                except Exception as e:
                                    print(f"[DEBUG] Error parsing {feed_name}: {e}")
                                    continue

                except Exception as e:
                    print(f"[DEBUG] Error fetching {feed_name} ({rss_url}): {e}")
                    continue

        label = f"📰 News" + (f" ({location})" if location else "")
        return ([], label)

    except asyncio.TimeoutError:
        label = f"📰 News" + (f" ({location})" if location else "")
        return ([], label)
    except Exception as e:
        print(f"[DEBUG] News error: {e}")
        label = f"📰 News" + (f" ({location})" if location else "")
        return ([], label)

# ----------------------------------------
# Weather Alerts Listener
# ----------------------------------------

# Track seen alerts to avoid duplicates
SEEN_ALERTS = set()  # Stores (identifier, sent_time) tuples

# Debug flag for weather alerts (set to True for verbose logging)
WEATHER_ALERT_DEBUG = False

def wa_log(msg: str):
    """Conditional logging for weather alerts."""
    if WEATHER_ALERT_DEBUG:
        print(msg)

import xml.etree.ElementTree as ET
import datetime

async def summarize_alert_with_ai(
    session: aiohttp.ClientSession,
    alert: dict,
    location: str | None = None,
) -> str:
    """
    Use the LLM to create a concise, natural summary of a weather alert.
    Returns a multi-part summary that will be chunked into 140-char messages.
    """
    event = alert.get("event", "Weather alert")
    headline = alert.get("headline", "")
    area = alert.get("area", "")
    desc = alert.get("description", "")
    severity = alert.get("severity", "")

    # Pick emoji
    icon = "🟡"
    sev_lower = severity.lower()
    ev_lower = event.lower()
    if "warning" in ev_lower or sev_lower in ("severe", "extreme"):
        icon = "🔴"
    elif "watch" in ev_lower:
        icon = "🟠"
    elif "advisory" in ev_lower:
        icon = "🔵"

    loc_display = (location or "").strip() or "this area"

    # Show primary area only
    primary_area = area.split(",")[0].strip() if area else ""

    # Build prompt for LLM (simplified to reduce instruction echoing)
    prompt = f"""Weather alert to summarize:

Event: {event}
Headline: {headline}
Area: {primary_area}
Severity: {severity}
Description: {desc}

Provide a concise summary starting with {icon} [headline/event] for {loc_display}, then include Area, What, When, and key impacts. 
Use multiple short lines (each ≤140 characters)."""

    system_extra = (
        "You are summarizing weather alerts for a radio messaging system. "
        "Output ONLY the summary text. Do NOT include reasoning, thinking, or <think> tags. "
        "Do NOT repeat or echo the instructions. Do NOT mention character limits, formatting requirements, or instructions. "
        "CRITICAL: Start immediately with the alert summary (emoji + headline). "
        "Each line must be ≤140 characters. Use newlines to separate sections. "
        "Be direct, factual, and concise. Output ONLY the weather alert summary, nothing else."
    )

    try:
        summary = await query_lmstudio(
            session,
            prompt,
            system_extra=system_extra,
            max_tokens=500,
        )

        # Clean up any LLM error messages
        if summary.startswith("LLM error"):
            # Fallback to manual summary
            return summarize_alert_for_mesh(alert, location)

        # Strip out reasoning blocks (like <think>)
        summary = strip_think_blocks(summary)

        # If after stripping we have nothing useful, fallback
        if not summary or len(summary.strip()) < 20:
            return summarize_alert_for_mesh(alert, location)

        # Clean up: remove any remaining reasoning artifacts
        # Look for patterns like "First, the user wants..." or "I need to..."
        lines = summary.split("\n")
        cleaned_lines = []
        skip_until_icon = True  # Skip everything until we see the emoji/icon

        for line in lines:
            line = line.strip()
            if not line:
                continue

            line_lower = line.lower()

            # Skip lines that look like reasoning, meta-commentary, or instruction text (check anywhere in line, not just start)
            reasoning_indicators = [
                "first,", "i need to", "i should", "the user wants", "outline",
                "i'm ", "i am ", "let me", "check character", "count characters",
                "ensure each line", "structure based", "let me outline",
                "<think>", "reasoning", "meshllm", "meshcore",
                "now, i need", "so, first", "from the details", "additional info from",
                # Instruction text patterns (LLM echoing the prompt)
                "alert concisely", "each under 140", "it specifies", "specifies the format",
                "format:", "start with:", "then include:", "keep it concise",
                "use natural language", "be direct, factual", "split across multiple",
                "will be split", "separated by newlines", "multiple messages",
                "each ≤140", "each <140", "must be ≤140", "must be <140",
                "critical:", "critical constraint", "count characters carefully"
            ]
            if any(indicator in line_lower for indicator in reasoning_indicators):
                continue

            # Look for the actual summary start (should have emoji or start with key words)
            if skip_until_icon:
                # Check if this line starts the actual summary
                # Must have emoji OR start with alert keywords OR contain actual weather content
                has_icon = any(icon in line for icon in ["🔴", "🟠", "🟡", "🔵"])
                starts_with_alert_keyword = (
                    line_lower.startswith(("area:", "what:", "when:", "where:", "why:", "who:")) or
                    line_lower.startswith(("winter", "storm", "warning", "watch", "advisory", "alert"))
                )
                contains_weather_content = (
                    headline.lower()[:20] in line_lower or
                    event.lower()[:15] in line_lower or
                    any(term in line_lower for term in [
                        "winter storm", "blowing snow", "heavy snow", "freezing rain",
                        "wind warning", "storm warning", "weather alert", "visibility",
                        "roads and", "travel", "cm", "km/h", "degrees"
                    ])
                )
                
                if has_icon or starts_with_alert_keyword or contains_weather_content:
                    skip_until_icon = False
                else:
                    # Still in reasoning/metadata/instructions, skip it
                    continue

            cleaned_lines.append(line)

        if not cleaned_lines:
            return summarize_alert_for_mesh(alert, location)

        # Final cleanup: remove Environment Canada boilerplate and instruction text
        final_lines = []
        for line in cleaned_lines:
            line_lower = line.lower()
            # Skip lines with contact info, hashtags, boilerplate, or instruction text
            if any(skip in line_lower for skip in [
                "@ec.gc.ca", "@ec.gc", "onstorm@", "abstorm@", "bcstorm@",
                "#onstorm", "#abstorm", "#bcstorm", "#qcstorm",
                "report via email", "call 1-800", "post reports on",
                "monitor updates", "monitor alerts", "stay informed: report",
                "environment and climate change", "environment canada",
                # Instruction text that might have slipped through
                "alert concisely", "each under 140", "it specifies", "specifies the format",
                "format:", "start with:", "then include:", "keep it concise",
                "use natural language", "be direct, factual", "split across multiple",
                "will be split", "separated by newlines", "multiple messages",
                "each ≤140", "each <140", "must be ≤140", "must be <140",
                "critical:", "critical constraint", "count characters carefully"
            ]):
                continue
            # Remove email addresses and hashtags from lines (keep the rest)
            line = re.sub(r'\S+@\S+\.\S+', '', line)  # Remove emails
            line = re.sub(r'#\w+', '', line)  # Remove hashtags
            line = line.strip()
            if line and len(line) > 5:  # Keep non-empty lines with actual content
                final_lines.append(line)

        if not final_lines:
            return summarize_alert_for_mesh(alert, location)

        # Final pass: remove any lines that look like reasoning fragments or mid-word cuts
        # (e.g., "blo..." from "blowing" being cut, or lines starting with lowercase that are clearly fragments)
        truly_final_lines = []
        for line in final_lines:
            line_stripped = line.strip()
            # Skip lines that look like mid-word fragments (start with lowercase, very short, or end with "...")
            if (len(line_stripped) < 4 or 
                (line_stripped.endswith("...") and len(line_stripped) < 10) or
                (line_stripped[0].islower() and len(line_stripped) < 15 and 
                 not any(icon in line_stripped for icon in ["🔴", "🟠", "🟡", "🔵"]))):
                # This might be a fragment, skip it unless it's clearly valid content
                line_lower = line_stripped.lower()
                if not (line_lower.startswith(("area:", "what:", "when:", "where:", "why:")) or
                        any(icon in line_stripped for icon in ["🔴", "🟠", "🟡", "🔵"])):
                    continue
            truly_final_lines.append(line_stripped)

        if not truly_final_lines:
            return summarize_alert_for_mesh(alert, location)

        return "\n".join(truly_final_lines).strip()
    except Exception as e:
        print(f"[WEATHER ALERTS] Error getting AI summary: {e}")
        # Fallback to manual summary
        return summarize_alert_for_mesh(alert, location)


def summarize_alert_for_mesh(alert: dict, location: str | None = None) -> str:
    """
    Build a detailed multi-part summary for an alert that will be chunked.
    Returns a string with newlines separating logical sections.
    """
    event = (alert.get("event") or "Weather alert").strip()
    headline = (alert.get("headline") or "").strip()
    area = (alert.get("area") or "").strip()
    desc = (alert.get("description") or "").strip()
    severity = (alert.get("severity") or "").strip()

    # Pick an emoji based on severity/event
    icon = "🟡"
    sev_lower = severity.lower()
    ev_lower = event.lower()
    if "warning" in ev_lower or sev_lower in ("severe", "extreme"):
        icon = "🔴"
    elif "watch" in ev_lower:
        icon = "🟠"
    elif "advisory" in ev_lower:
        icon = "🔵"

    loc_display = (location or "").strip() or "this area"

    # Build multi-part message
    parts = []

    # Part 1: Header with icon, event, headline, location
    header = f"{icon} {headline or event}"
    if headline and headline.lower() != ev_lower:
        header += f" | {event}"
    header += f" for {loc_display}"
    parts.append(header)

    # Part 2: Area (truncated if too long)
    if area:
        # Show primary area only (first in list)
        primary_area = area.split(",")[0].strip()
        if len(primary_area) > 100:
            primary_area = primary_area[:97] + "..."
        parts.append(f"Area: {primary_area}")

    # Part 3-5: Extract key info from description
    if desc:
        # Clean up description: remove extra whitespace, split by sections
        desc_lines = [line.strip() for line in desc.split("\n") if line.strip()]

        # Find key sections
        what_section = []
        when_section = []
        other_info = []
        current_section = None

        for line in desc_lines:
            line_lower = line.lower()
            if line_lower.startswith("what:"):
                current_section = "what"
                continue
            elif line_lower.startswith("when:"):
                current_section = "when"
                continue
            elif line_lower.startswith("additional") or line_lower.startswith("###"):
                current_section = "other"
                continue

            if current_section == "what":
                what_section.append(line)
            elif current_section == "when":
                when_section.append(line)
            elif current_section == "other":
                if not line.startswith("#"):
                    other_info.append(line)
            else:
                # No section header yet, treat as intro
                if not what_section and len(line) > 20:
                    what_section.append(line)

        # Add What section
        if what_section:
            what_text = " ".join(what_section[:3])  # First 3 lines max
            if len(what_text) > 120:
                what_text = what_text[:117] + "..."
            parts.append(f"What: {what_text}")

        # Add When section
        if when_section:
            when_text = " ".join(when_section[:2])  # First 2 lines max
            if len(when_text) > 120:
                when_text = when_text[:117] + "..."
            parts.append(f"When: {when_text}")

        # Add additional info if short
        if other_info and len(other_info) > 0:
            other_text = " ".join(other_info[:2])  # First 2 lines max
            if len(other_text) > 120:
                other_text = other_text[:117] + "..."
            if other_text.strip():
                parts.append(other_text)

    # Join with newlines - chunk_for_mesh will split on newlines and word boundaries
    summary = "\n".join(parts)
    return summary

# build_mesh_alert_chunks removed - use summarize_alert_for_mesh + chunk_for_mesh directly

# ----------------------------------------
# Weather alert location helpers
# ----------------------------------------

# Minimal city → keyword mapping. You can expand this as you like.
LOCATION_KEYWORDS = {
    # Ontario
    "ottawa": [
        "ottawa", "ottawa (kanata - orleans)", "kanata", "orleans", "gatineau"
    ],
    "thunder bay": [
        "thunder bay", "city of thunder bay"
    ],
    "toronto": [
        "city of toronto", "toronto"
    ],
    "kingston": [
        "kingston"
    ],
    "sudbury": [
        "sudbury", "greater sudbury"
    ],
    # Quebec
    "montreal": [
        "montreal", "montréal", "greater montreal", "laval", "longueuil"
    ],
    "quebec city": [
        "quebec", "québec", "québec city"
    ],
}


def get_location_keywords(location: str | None) -> list[str]:
    """Return lowercase keywords for the requested location."""
    if not location:
        return []

    loc_norm = location.strip().lower()
    # If we have a predefined set, use it, otherwise just use the name itself
    for key, kws in LOCATION_KEYWORDS.items():
        if loc_norm == key or loc_norm in key or key in loc_norm:
            return [kw.lower() for kw in kws]

    return [loc_norm]


def alert_matches_location_text(
    area_text: str,
    description_text: str,
    location: str | None,
) -> bool:
    """
    Strict: only treat an alert as relevant if the requested location
    (or one of its aliases) appears in areaDesc or description.
    Prefers alerts where the city appears first/early in the area list.
    """
    if not location:
        # No specific city requested → you *could* return all alerts, but
        # to avoid spam we default to False here; the caller can handle None.
        return False

    keywords = get_location_keywords(location)
    haystack = f"{area_text}\n{description_text}".lower()

    # Check if any keyword appears
    matched_keyword = None
    for kw in keywords:
        if kw and kw in haystack:
            matched_keyword = kw
            break

    if not matched_keyword:
        return False

    # Prefer alerts where the city appears first in the area list
    # Split area_text by comma to check position
    if area_text:
        areas = [a.strip().lower() for a in area_text.split(",")]
        # Check if the matched keyword appears in the first area (or first few)
        for i, area in enumerate(areas[:3]):  # Check first 3 areas
            if matched_keyword in area:
                # If it's in the first area, or the first area is short, it's likely the primary
                if i == 0 or len(areas[0]) < 50:
                    return True

        # If keyword appears but not in first few areas, still match but with lower priority
        # (we'll handle priority in the caller by sorting)
        return True

    # If no area_text but keyword in description, match it
    return True


def get_regions_for_location(location: str | None) -> list[str]:
    """
    Map a location to Environment Canada weather alert region codes.
    Returns list of region codes to check. If location is None or unknown, returns all regions.
    """
    # Environment Canada region codes:
    # CWTO - Ontario
    # CWTQ - Quebec
    # CWTP - Pacific (BC, Yukon)
    # CWTA - Atlantic (NS, NB, PE, NL)
    # CWTM - Manitoba
    # CWTS - Saskatchewan
    # CWTN - Nunavut/NWT
    # CWTA-AB - Alberta (or may be separate)
    
    if not location:
        # No location specified - check all regions
        return ["CWTO", "CWTQ", "CWTP", "CWTA", "CWTM", "CWTS", "CWTN"]
    
    loc_lower = location.lower().strip()
    
    # Ontario cities
    ontario_keywords = ["ottawa", "toronto", "hamilton", "london", "windsor", "thunder bay", 
                       "sudbury", "kingston", "kitchener", "waterloo", "mississauga", "brampton",
                       "oakville", "burlington", "barrie", "guelph", "cambridge", "oshawa",
                       "whitby", "ajax", "pickering", "markham", "richmond hill", "vaughan"]
    
    # Quebec cities
    quebec_keywords = ["montreal", "montréal", "quebec", "québec", "laval", "longueuil",
                      "gatineau", "sherbrooke", "saguenay", "trois-rivières", "trois rivieres",
                      "saint-jean-sur-richelieu", "drummondville", "granby"]
    
    # British Columbia cities
    bc_keywords = ["vancouver", "victoria", "surrey", "burnaby", "richmond", "coquitlam",
                  "kelowna", "abbotsford", "langley", "north vancouver", "west vancouver",
                  "kamloops", "prince george", "nanaimo", "chilliwack"]
    
    # Alberta cities
    alberta_keywords = ["calgary", "edmonton", "red deer", "lethbridge", "medicine hat",
                       "grande prairie", "airdrie", "st. albert", "saint albert"]
    
    # Manitoba cities
    manitoba_keywords = ["winnipeg", "brandon", "steinbach", "thompson", "portage la prairie"]
    
    # Saskatchewan cities
    saskatchewan_keywords = ["saskatoon", "regina", "prince albert", "moose jaw", "swift current"]
    
    # Atlantic provinces
    atlantic_keywords = ["halifax", "st. john's", "saint john's", "charlottetown", "fredericton",
                        "moncton", "saint john", "dartmouth", "sydney", "corner brook"]
    
    # Check which region(s) to search
    if any(kw in loc_lower for kw in ontario_keywords):
        return ["CWTO"]
    elif any(kw in loc_lower for kw in quebec_keywords):
        return ["CWTQ"]
    elif any(kw in loc_lower for kw in bc_keywords):
        return ["CWTP"]
    elif any(kw in loc_lower for kw in alberta_keywords):
        # Alberta - check all regions since exact region code may vary, location filter will handle it
        return ["CWTO", "CWTQ", "CWTP", "CWTA", "CWTM", "CWTS", "CWTN"]
    elif any(kw in loc_lower for kw in manitoba_keywords):
        return ["CWTM"]
    elif any(kw in loc_lower for kw in saskatchewan_keywords):
        return ["CWTS"]
    elif any(kw in loc_lower for kw in atlantic_keywords):
        return ["CWTA"]
    else:
        # Unknown location - check all regions
        return ["CWTO", "CWTQ", "CWTP", "CWTA", "CWTM", "CWTS", "CWTN"]


async def fetch_canadian_weather_alerts(
    session: aiohttp.ClientSession,
    location: str | None = None,
) -> list[dict]:
    """
    Fetch weather warnings/watches/advisories from Environment Canada's CAP feed.

    - Discovers available date directories from the server instead of guessing dates.
    - Checks today's date directory.
    - Determines which regions to check based on location (or checks all if unknown).
    - If `location` is provided, filters alerts so that only alerts whose
      area/description mention that location are returned.

    Returns a list of dicts with:
        identifier, event, headline, description, area,
        severity, urgency, certainty, sent_time, effective, expires
    """
    import xml.etree.ElementTree as ET
    from datetime import datetime, timedelta, date

    # Base URL structure: https://dd.weather.gc.ca/{YYYYMMDD}/WXO-DD/alerts/cap/{YYYYMMDD}/
    # There's no "today" alias, so we need to construct dates directly
    base_url_template = "https://dd.weather.gc.ca/{date}/WXO-DD/alerts/cap/{date}"
    ns = "urn:oasis:names:tc:emergency:cap:1.2"

    # Determine which regions to check based on location
    regions = get_regions_for_location(location)

    headers = {
        "User-Agent": "MeshCoreWeatherBot/1.0 (contact: meshcore-test)"
    }

    def get_text(parent: ET.Element, local_name: str) -> str:
        """Helper to get text from namespaced or non-namespaced child."""
        for tag in (f"{{{ns}}}{local_name}", local_name):
            elem = parent.find(tag)
            if elem is not None and elem.text:
                return elem.text.strip()
        return ""

    alerts: list[dict] = []
    seen_ids: set[str] = set()

    # Debug log to see what we're actually searching for
    print(
        f"[WEATHER ALERTS] Fetching alerts for location='{location}' "
        f"(keywords: {get_location_keywords(location) if location else 'none - showing all'})"
    )
    print(f"[WEATHER ALERTS] Checking regions: {regions}")

    # Generate date string for today only (UTC) - based on current system time
    from datetime import datetime, timezone
    today_dt = datetime.now(timezone.utc)
    today = today_dt.strftime("%Y%m%d")
    date_strings = [today]

    print(f"[WEATHER ALERTS] Current UTC time: {today_dt.strftime('%Y-%m-%d %H:%M:%S UTC')}")
    print(f"[WEATHER ALERTS] Trying dates: {date_strings}")

    # Try today's date only
    for date_str in date_strings:
        # Build the base URL for this date: /{YYYYMMDD}/WXO-DD/alerts/cap/{YYYYMMDD}/
        date_base_url = base_url_template.format(date=date_str)

        for region in regions:
            region_base = f"{date_base_url}/{region}/"
            try:
                # List the region directory for that date
                print(
                    f"[WEATHER ALERTS] Trying region {region} at {region_base}"
                )
                async with session.get(
                    region_base,
                    headers=headers,
                    timeout=aiohttp.ClientTimeout(total=15),
                ) as resp:
                    if resp.status != 200:
                        print(
                            f"[WEATHER ALERTS] No directory listing for "
                            f"{region_base} (HTTP {resp.status})"
                        )
                        continue
                    listing = await resp.text()
            except Exception as e:
                print(f"[WEATHER ALERTS] Error listing {region_base}: {e}")
                continue

            # Extract hour subdirectories (e.g. 10/, 13/, 18/)
            hour_dirs = sorted(
                {
                    int(m.group(1))
                    for m in re.finditer(r'href="([0-9]{2})/', listing)
                },
                reverse=True,  # newest hours first
            )
            if not hour_dirs:
                continue

            for hour in hour_dirs:
                hour_url = f"{region_base}{hour:02d}/"
                try:
                    async with session.get(
                        hour_url,
                        headers=headers,
                        timeout=aiohttp.ClientTimeout(total=15),
                    ) as hresp:
                        if hresp.status != 200:
                            continue
                        hour_listing = await hresp.text()
                except Exception:
                    continue

                # Find CAP files
                cap_files = [
                    m.group(1)
                    for m in re.finditer(r'href="([^"]+\.cap)"', hour_listing)
                ]
                if not cap_files:
                    continue


                for cap_name in cap_files:
                    cap_url = f"{hour_url}{cap_name}"
                    try:
                        async with session.get(
                            cap_url,
                            headers=headers,
                            timeout=aiohttp.ClientTimeout(total=15),
                        ) as cap_resp:
                            if cap_resp.status != 200:
                                continue
                            cap_content = await cap_resp.text()
                    except Exception:
                        continue

                    # Parse CAP XML
                    try:
                        root = ET.fromstring(cap_content)
                    except ET.ParseError as e:
                        print(
                            f"[WEATHER ALERTS] Failed to parse CAP XML from {cap_url}: {e}"
                        )
                        continue

                    # CAP may be a single <alert> or multiple alerts
                    # Try with namespace first
                    cap_alerts = root.findall(f".//{{{ns}}}alert")

                    if not cap_alerts:
                        # Try without namespace
                        cap_alerts = root.findall(".//alert")

                    # Also check if root itself is an alert
                    if root.tag.endswith("alert") or root.tag == f"{{{ns}}}alert":
                        if root not in cap_alerts:
                            cap_alerts.insert(0, root)

                    if not cap_alerts:
                        continue

                    for alert in cap_alerts:
                        # Identifier (for dedup)
                        identifier = get_text(alert, "identifier") or cap_name
                        if identifier in seen_ids:
                            continue
                        seen_ids.add(identifier)

                        status = get_text(alert, "status").lower()
                        msg_type = get_text(alert, "msgType")
                        scope = get_text(alert, "scope").lower()

                        if status != "actual":
                            continue
                        if msg_type not in ("Alert", "Update"):
                            continue
                        if scope not in ("public", ""):
                            continue

                        info = None
                        for tag in (f"{{{ns}}}info", "info"):
                            info = alert.find(tag)
                            if info is not None:
                                break
                        if info is None:
                            print(f"[WEATHER ALERTS] Skipping - no <info> element found")
                            continue

                        event = get_text(info, "event") or "Weather alert"
                        headline = get_text(info, "headline")
                        description = get_text(info, "description")
                        severity = get_text(info, "severity") or "Unknown"
                        urgency = get_text(info, "urgency") or "Unknown"
                        certainty = get_text(info, "certainty") or "Unknown"
                        sent_time = get_text(alert, "sent")
                        effective_time = get_text(info, "effective")
                        expires_time = get_text(info, "expires")

                        # Collect areaDesc entries
                        area_descs: list[str] = []
                        for tag in (f"{{{ns}}}area", "area"):
                            for area in info.findall(tag):
                                area_desc = get_text(area, "areaDesc")
                                if area_desc:
                                    area_descs.append(area_desc)
                        area_text = ", ".join(area_descs) if area_descs else ""

                        # Strict location filter
                        if location:
                            matches = alert_matches_location_text(
                                area_text, description, location
                            )
                            if not matches:
                                continue

                            # Additional filtering: prefer alerts where the city is the primary area
                            # Check if location appears in first area (not buried in a long list)
                            keywords = get_location_keywords(location)
                            area_lower = area_text.lower()
                            is_primary = False

                            if area_text:
                                areas = [a.strip() for a in area_text.split(",")]
                                first_area = areas[0].lower() if areas else ""
                                # Check if any keyword matches the first area
                                for kw in keywords:
                                    if kw in first_area:
                                        # If first area is short or contains the city name prominently
                                        if len(areas[0]) < 60 or kw in areas[0].lower():
                                            is_primary = True
                                            break

                            # If it's not primary and we already have alerts, skip it
                            # This helps avoid "Thunder Bay + 20 other cities" alerts
                            if not is_primary and alerts:
                                # Only skip if we have at least one primary alert already
                                has_primary = any(
                                    any(kw in (a.get("area", "").split(",")[0].lower() if a.get("area") else "")
                                        for kw in keywords)
                                    for a in alerts
                                )
                                if has_primary:
                                    continue

                        alerts.append(
                            {
                                "identifier": identifier,
                                "event": event,
                                "headline": headline,
                                "description": description,
                                "area": area_text,
                                "severity": severity,
                                "urgency": urgency,
                                "certainty": certainty,
                                "sent_time": sent_time,
                                "effective": effective_time,
                                "expires": expires_time,
                            }
                        )

    # Deduplicate and prioritize: same event + same primary area = duplicate
    if location and alerts:
        keywords = get_location_keywords(location)
        deduped = []
        seen_combos = set()

        # Sort by relevance: alerts where city is in first area come first
        def relevance_score(alert):
            area = alert.get("area", "").lower()
            if not area:
                return 0
            first_area = area.split(",")[0] if "," in area else area
            for kw in keywords:
                if kw in first_area:
                    # If it's the first area and short, highest priority
                    if len(first_area) < 60:
                        return 2
                    # If in first area but longer, medium priority
                    return 1
            return 0

        # Sort by relevance (highest first), then by sent_time (newest first)
        alerts.sort(key=lambda a: (relevance_score(a), a.get("sent_time", "")), reverse=True)

        for alert in alerts:
            # Create a deduplication key: event + first area
            area = alert.get("area", "")
            first_area = area.split(",")[0].strip().lower() if area else ""
            event = alert.get("event", "").lower()
            combo_key = f"{event}|{first_area}"

            if combo_key not in seen_combos:
                seen_combos.add(combo_key)
                deduped.append(alert)

        alerts = deduped

    # Limit to top 3 most relevant alerts
    if len(alerts) > 3:
        alerts = alerts[:3]

    print(f"[WEATHER ALERTS] Returning {len(alerts)} filtered alert(s).")
    return alerts




async def weather_alerts_listener(
    mesh,
    session: aiohttp.ClientSession,
    check_interval: int = 120,
    report_interval: int = 3600,
):
    """
    Background task that periodically checks for new weather warnings/watches
    and sends notifications via MeshCore.

    - Checks every `check_interval` seconds.
    - Sends NEW alerts immediately.
    - Optionally re-sends all active alerts every `report_interval` seconds
      (set report_interval=0 to disable the hourly recap).
    """
    global SEEN_ALERTS

    print(
        f"[WEATHER ALERTS] Listener started, checking every {check_interval}s, "
        f"reporting every {report_interval}s"
    )

    pending_alerts = []  # Accumulate alerts between reports
    last_report_time = time.time()   # Track when we last sent notifications

    async def send_alert_message(alert: dict):
        """Format and send a single alert to both channels."""
        event_type = alert.get("event", "Weather alert")
        severity = alert.get("severity", "")

        # Determine emoji based on severity
        if severity == "Extreme":
            emoji = "🔴"
        elif severity == "Severe":
            emoji = "🟠"
        else:
            emoji = "🟡"

        # Simple format: just icon + event type
        alert_msg = f"{emoji} {event_type}"

        # Truncate if needed
        if len(alert_msg) > MESHCORE_MSG_LIMIT:
            alert_msg = smart_truncate(alert_msg, MESHCORE_MSG_LIMIT)

        for chan in [CADCAN_CHAN, TESTING_CHAN]:
            try:
                result = await mesh.commands.send_chan_msg(chan, alert_msg)
                if result.type == EventType.ERROR:
                    print(f"[WEATHER ALERTS] Error sending to CH{chan}: {result.payload}")
                else:
                    print(f"[WEATHER ALERTS] Sent alert to CH{chan}: {event_type}")
            except Exception as e:
                print(f"[WEATHER ALERTS] Exception sending to CH{chan}: {e}")

        # Tiny pause so we don't hammer the mesh
        await asyncio.sleep(1)

    while True:
        try:
            await asyncio.sleep(check_interval)

            print("[WEATHER ALERTS] Checking for new alerts...")
            # Listener monitors Ottawa by default (was using CWTO region only)
            alerts = await fetch_canadian_weather_alerts(session, "Ottawa")

            if not alerts:
                print("[WEATHER ALERTS] No alerts from feed this cycle.")
                continue

            new_alerts = []
            for alert in alerts:
                # New system returns strings, not dicts
                if isinstance(alert, str):
                    # Use the alert string itself as the key for tracking
                    alert_key = (alert[:50], "")  # Use first 50 chars as identifier
                else:
                    # Old dict format (shouldn't happen with new system)
                    alert_key = (alert.get("identifier", ""), alert.get("sent_time", ""))

                if alert_key not in SEEN_ALERTS:
                    SEEN_ALERTS.add(alert_key)
                    new_alerts.append(alert)

            if new_alerts:
                print(
                    f"[WEATHER ALERTS] Found {len(new_alerts)} new alert(s) "
                    f"(pending before add: {len(pending_alerts)})"
                )
                # Add to pending list
                pending_alerts.extend(new_alerts)

                # 🚨 SEND NEW ALERTS IMMEDIATELY
                for alert in new_alerts:
                    if isinstance(alert, str):
                        # New format: alert is already a formatted string
                        for chan in [CADCAN_CHAN, TESTING_CHAN]:
                            try:
                                result = await mesh.commands.send_chan_msg(chan, alert)
                                if result.type == EventType.ERROR:
                                    print(f"[WEATHER ALERTS] Error sending to CH{chan}: {result.payload}")
                                else:
                                    print(f"[WEATHER ALERTS] Sent alert to CH{chan}")
                            except Exception as e:
                                print(f"[WEATHER ALERTS] Exception sending to CH{chan}: {e}")
                        await asyncio.sleep(1)
                    else:
                        # Old dict format
                        await send_alert_message(alert)

                # Reset report timer so hourly recap counts from the last real alert
                last_report_time = time.time()
            else:
                print(
                    f"[WEATHER ALERTS] No new alerts "
                    f"(total active this cycle: {len(alerts)}, pending: {len(pending_alerts)})"
                )

            # Optional hourly recap
            current_time = time.time()
            if report_interval > 0:
                time_since_last_report = current_time - last_report_time

                if time_since_last_report >= report_interval and pending_alerts:
                    print(
                        f"[WEATHER ALERTS] Sending hourly recap with "
                        f"{len(pending_alerts)} alert(s)"
                    )
                    for alert in pending_alerts:
                        await send_alert_message(alert)

                pending_alerts = []
                last_report_time = current_time
                print("[WEATHER ALERTS] Hourly recap sent, reset pending alerts")

            # Clean up old SEEN_ALERTS entries (keep last 500)
            if len(SEEN_ALERTS) > 1000:
                seen_list = list(SEEN_ALERTS)
                SEEN_ALERTS = set(seen_list[-500:])
                print(
                    f"[WEATHER ALERTS] Cleaned up old alerts, "
                    f"SEEN_ALERTS size now {len(SEEN_ALERTS)}"
                )

        except Exception as e:
            print(f"[WEATHER ALERTS] Error in listener loop: {e}")
            import traceback
            traceback.print_exc()
            # Don't die; just keep going
            continue

# ----------------------------------------
# Smart Command Detection
# ----------------------------------------

def detect_command_from_keywords(text: str) -> tuple:
    """
    Detect command keywords in a message and return (command_name, location/params).
    Returns (None, None) if no command keyword found.
    """
    text_lower = text.lower()

    # Map keywords to commands
    command_keywords = {
        "weather": "weather",
        "forecast": "forecast",
        "sunshine": "sunshine",
        "sun": "sunshine",
        "solar": "sunshine",
        "news": "news",
        "headline": "news",
        "ai": "ai",
        "llm": "ai",
        "ask": "ai",
        "question": "ai",
    }

    # Check for keywords (as whole words to avoid false matches)
    import re
    for keyword, command in command_keywords.items():
        # Match keyword as whole word (not part of another word)
        pattern = r'\b' + re.escape(keyword) + r'\b'
        if re.search(pattern, text_lower):
            # Try to extract location/params
            # For weather/forecast/sunshine: look for city names before or after the keyword
            if command in ["weather", "forecast", "sunshine"]:
                # Find the keyword position
                keyword_pos = text_lower.find(keyword)
                if keyword_pos != -1:
                    # Try to get location from before the keyword (common pattern: "Ottawa weather")
                    before_keyword = text[:keyword_pos].strip()
                    # Remove common question words and punctuation from the end
                    before_keyword = re.sub(r'[?,\s]+$', '', before_keyword)
                    # Get last few words before keyword (likely the location)
                    before_words = before_keyword.split()[-3:]  # Last 3 words
                    location_before = " ".join(before_words).strip()

                    # Also try after the keyword
                    after_keyword = text[keyword_pos + len(keyword):].strip()
                    after_keyword = re.sub(r'^[?,\s]+', '', after_keyword)
                    after_words = after_keyword.split()[:3]
                    location_after = " ".join(after_words).rstrip('?.,!')

                    # Prefer location before keyword, fallback to after
                    location = location_before if location_before and len(location_before) > 1 else location_after
                    location = location.strip()

                    # Clean up common words that might have been captured
                    location = re.sub(r'^(what|what\'s|whats|is|the|for|in|at|a|an|@|\[|\]|inuredbot)\s+', '', location, flags=re.IGNORECASE)
                    location = location.strip()

                    # Remove trailing apostrophes and common words
                    location = re.sub(r'\'s$', '', location, flags=re.IGNORECASE)
                    location = location.strip()

                    # Remove any remaining bot tags or special characters
                    location = re.sub(r'@\[.*?\]', '', location, flags=re.IGNORECASE)
                    location = location.strip()

                    # Remove username patterns (e.g., "Inured:", "User:")
                    location = re.sub(r'^[A-Za-z0-9_]+:\s*', '', location)
                    location = location.strip()

                    # If location is empty, contains only common words, or is too short, return empty (will default to Ottawa)
                    if not location or len(location) < 2 or location.lower() in ['what', 'is', 'the', 'for', 'in', 'at', 'a', 'an', 'inured']:
                        return (command, "")

                    return (command, location)
                return (command, "")
            elif command == "news":
                # For news, try to extract location and number
                keyword_pos = text_lower.find(keyword)
                if keyword_pos != -1:
                    after_keyword = text[keyword_pos + len(keyword):].strip()
                    after_keyword = re.sub(r'^[?,\s]+', '', after_keyword)
                    words = after_keyword.split()[:4]  # Allow more words for news
                    location = " ".join(words).rstrip('?.,!')
                    return (command, location)
                return (command, "")
            elif command == "ai":
                # For AI, extract the question
                keyword_pos = text_lower.find(keyword)
                if keyword_pos != -1:
                    after_keyword = text[keyword_pos + len(keyword):].strip()
                    after_keyword = re.sub(r'^[?,\s]+', '', after_keyword)
                    # Take the rest as the question
                    question = after_keyword.rstrip('?.,!')
                    return (command, question)
                return (command, "")

    return (None, None)

# ----------------------------------------
# Bot logic
# ----------------------------------------

async def main():
    mesh = await MeshCore.create_ble(BOT_DEVICE_NAME, debug=False)
    print("Connected to MeshCore device, starting message loop...")

    session = aiohttp.ClientSession()

    async def on_channel_message(event):
        msg = event.payload
        text = msg.get("text", "").strip()
        chan = msg.get("channel_idx")
        src = msg.get("pubkey_prefix")

        # Per-user ID for context (derived before logging so you can see it)
        user_id = get_user_id(msg)

        print(f"[CH{chan}] {src} ({user_id}): {text}")

        # ==========================================
        # CENTRALIZED ROUTE TRACKING (all channels)
        # ==========================================
        # NOTE: Channel messages (CHANNEL_MSG_RECV) vs TRACE_DATA events:
        # - Channel messages: contain path_len (hop count) but NOT full path with repeater IDs
        #   The path_len is calculated by MeshCore firmware and included in message metadata
        # - TRACE_DATA events: contain full routing path with actual repeater node IDs
        #   These are generated when trace packets are sent (via send_trace())
        # So: path_len tells us HOW MANY hops, but TRACE_DATA tells us WHICH repeaters
        # Skip tracking for our own messages
        if user_id.lower() in ["inured", "inuredbot"] or (src and "inured" in str(src).lower()):
            # Don't track routes for our own messages
            pass
        else:
            # Use comprehensive path extraction function
            normalized_route = extract_path_from_message(msg, event=event, text=text)
            
            # Debug: print FULL message structure to see ALL available fields (only first few times)
            if len(ROUTE_NODE_COUNTS) == 0 and len(ROUTE_HOP_DIST) < 5:
                print(f"[ROUTE_DEBUG] ===== FULL MESSAGE PAYLOAD =====")
                print(f"[ROUTE_DEBUG] All keys: {list(msg.keys())}")
                print(f"[ROUTE_DEBUG] Full message: {json.dumps(msg, indent=2, default=str)}")
                print(f"[ROUTE_DEBUG] Extracted path: {normalized_route}")
                print(f"[ROUTE_DEBUG] path_len: {msg.get('path_len')}")
                print(f"[ROUTE_DEBUG] =====================================")
            
            # If we extracted a path, process it
            if normalized_route and len(normalized_route) >= 2:
                    # Track endpoints (source and destination)
                    ROUTE_ENDPOINT_COUNTS[normalized_route[0]] += 1      # source
                    ROUTE_ENDPOINT_COUNTS[normalized_route[-1]] += 1     # destination
                    
                    # Count only transit nodes (exclude first = source, last = destination)
                    for node in normalized_route[1:-1]:
                        ROUTE_NODE_COUNTS[node] += 1
                    
                    # Count edges (A -> B connections)
                    for i in range(len(normalized_route) - 1):
                        ROUTE_EDGE_COUNTS[(normalized_route[i], normalized_route[i+1])] += 1
                    
                    # Count full path
                    ROUTE_PATH_COUNTS[tuple(normalized_route)] += 1
                    
                    # Hop distribution (length of route = number of nodes)
                    ROUTE_HOP_DIST[len(normalized_route)] += 1
                    
                    # Persist to disk immediately
                    save_route_data()
                    
                    # Debug output
                    route_str = "→".join(normalized_route[:-1]) + f"→[{normalized_route[-1]}]"
                    transit_count = len(normalized_route) - 2 if len(normalized_route) > 2 else 0
                    print(f"[ROUTE] {route_str} ({len(normalized_route)} nodes, {transit_count} transit)")
                    
                    # Also log to JSONL for dataset
                    try:
                        log_route_event(msg, normalized_route)
                    except Exception as e:
                        print(f"[ROUTE] Error logging route event: {e}")
            
            # Fallback: track path_len if available (when full path isn't)
            # NOTE: path_len is calculated by MeshCore firmware and tells us HOW MANY hops
            # but NOT which specific repeaters. To get repeater IDs, we need TRACE_DATA events.
            # The path_len is already in the message metadata - we're just reading it.
            elif msg.get("path_len") is not None:
                path_len = msg.get("path_len")
                if path_len > 0:  # Only track multi-hop messages
                    ROUTE_HOP_DIST[path_len] += 1
                    # Save hop_dist data (even though we don't have repeater IDs yet)
                    save_route_data()
                    print(f"[ROUTE] path_len={path_len} hops (MeshCore calculated this, but no repeater IDs in channel msg - need TRACE_DATA)")
            
            # Note: extract_path_from_message already checks all common routing fields,
            # so we don't need a separate loop here anymore
            
            # Alternative: track hop_count if available (separate check, not elif)
            if msg.get("hop_count") is not None:
                hop_count = msg.get("hop_count")
                if hop_count > 0:
                    ROUTE_HOP_DIST[hop_count] += 1
                    save_route_data()
                    print(f"[ROUTE] hop_count={hop_count}")

        t = text.lower()
        reply = None

        # ==========================================
        # Check if bot is tagged (@InuredBot) - required for all commands
        # ==========================================
        bot_tagged = "@inuredbot" in t or "@[inuredbot]" in t
        has_command = any(cmd in t for cmd in ["!weather", "!forecast", "!sunshine", "!ai", "!llm", "!forgetme", "!warn", "!audit_alerts", "!routes", "!routedebug"])

        # If there's a command but bot isn't tagged, ignore it
        if has_command and not bot_tagged:
            return  # Silently ignore commands that don't tag the bot

        # ==========================================
        # Auto-ACK for simple "test" messages (no tag required)
        # ==========================================
        if t.strip() == "test":
            await mesh.commands.send_chan_msg(chan, "Roger that. Test confirmed.")
            return

        # ==========================================
        # Forget-me command (per-user context reset) - requires bot tag
        # ==========================================
        if "!forgetme" in t.replace(" ", "") and bot_tagged:
            # Drop this user's context
            if user_id in USER_CONTEXT:
                USER_CONTEXT.pop(user_id, None)
                if user_id != "unknown":
                    msg_text = f"Fine, {user_id}. Wiped from my tiny robot brain."
                else:
                    msg_text = "Fine. Your chat history is gone from my tiny robot brain."
            else:
                msg_text = "There's nothing to forget. You barely talk to me anyway."

            # Ensure within MeshCore limit
            if len(msg_text) > MESHCORE_MSG_LIMIT:
                msg_text = smart_truncate(msg_text, MESHCORE_MSG_LIMIT)

            await mesh.commands.send_chan_msg(chan, msg_text)
            return

        # ==========================================
        # ROUTES COMMAND (requires bot tag)
        # ==========================================
        if "!routes" in t and bot_tagged:
            total_messages = sum(ROUTE_HOP_DIST.values())
            total_paths = sum(ROUTE_PATH_COUNTS.values())
            total_transit_nodes = len(ROUTE_NODE_COUNTS)
            total_endpoints = len(ROUTE_ENDPOINT_COUNTS)
            
            if total_messages == 0 and len(ROUTE_NODE_COUNTS) == 0:
                await mesh.commands.send_chan_msg(
                    chan,
                    "No route data yet. Listening to all channels... (Only hop counts, no node IDs yet)"
                )
                return

            parts = []
            
            # Show top repeaters (transit nodes only) - this is what you want!
            if ROUTE_NODE_COUNTS:
                top_repeaters = sorted(ROUTE_NODE_COUNTS.items(), key=lambda x: x[1], reverse=True)[:5]
                repeater_strs = [f"{node_id}:{count}" for node_id, count in top_repeaters]
                parts.append(f"Top transit: {' '.join(repeater_strs)}")
            
            # Show top endpoints (source/destination)
            if ROUTE_ENDPOINT_COUNTS:
                top_endpoints = sorted(ROUTE_ENDPOINT_COUNTS.items(), key=lambda x: x[1], reverse=True)[:3]
                endpoint_strs = [f"{node_id}:{count}" for node_id, count in top_endpoints]
                parts.append(f"Endpoints: {' '.join(endpoint_strs)}")
            
            # Show hop count distribution (only for multi-hop messages, exclude 0-hop/direct)
            if ROUTE_HOP_DIST:
                # Filter out 0-hop (direct messages) and only show messages that went through repeaters
                hop_items = []
                for h, c in ROUTE_HOP_DIST.items():
                    try:
                        h_int = int(h) if isinstance(h, str) else h
                        if h_int > 0:
                            hop_items.append((h_int, c))
                    except (ValueError, TypeError):
                        continue
                
                if hop_items:
                    hop_items = sorted(hop_items, key=lambda x: x[0])
                    hop_strs = [f"{h}h:{c}" for h, c in hop_items[:5]]
                    parts.append(f"Hops: {' '.join(hop_strs)}")
            
            # Show summary stats
            stats = []
            if total_paths > 0:
                stats.append(f"{total_paths} paths")
            if total_transit_nodes > 0:
                stats.append(f"{total_transit_nodes} transit nodes")
            if stats:
                parts.append(f"({', '.join(stats)}, {total_messages} msgs)")
            elif total_messages > 0:
                parts.append(f"({total_messages} msgs, no node IDs)")
            
            msg = " | ".join(parts) if parts else f"Tracked {total_messages} msgs"
            if len(msg) > MESHCORE_MSG_LIMIT:
                msg = smart_truncate(msg, MESHCORE_MSG_LIMIT)
            
            await mesh.commands.send_chan_msg(chan, msg)
            return
        
        # ==========================================
        # ROUTE DEBUG COMMAND - show next message structure (requires bot tag)
        # ==========================================
        if "!routedebug" in t and bot_tagged:
            await mesh.commands.send_chan_msg(
                chan,
                "Route debug enabled. Next 3 messages will show full structure."
            )
            # Set a flag to enable detailed debugging (we'll check this in the handler)
            # For now, just acknowledge - the debug code already runs for first few messages
            return

        # ==========================================
        # WEATHER COMMAND HANDLING (works on any channel, requires bot tag)
        # ==========================================
        weather_idx = t.find("!weather")
        if weather_idx != -1 and bot_tagged:
            # Extract location (if provided) after !weather
            after_cmd = text[weather_idx + len("!weather"):].strip()
            location = after_cmd if after_cmd else ""

            print(f"Weather command detected on CH{chan} from {src} ({user_id}), location={location!r}")

            raw_weather = await get_weather(session, location)

            # Check if there was a timeout or connection error, retry once
            is_error = (raw_weather.startswith("Weather: timeout") or
                       raw_weather.startswith("Weather: connection") or
                       raw_weather.startswith("Weather: SSL"))

            if is_error:
                # Send retry message
                retry_msg = "Timeout, retrying, one moment please"
                await mesh.commands.send_chan_msg(chan, retry_msg)
                await asyncio.sleep(2)  # Brief pause before retry

                # Retry the request
                raw_weather = await get_weather(session, location)

            # Ensure it fits within limit
            if len(raw_weather) > MESHCORE_MSG_LIMIT:
                weather_msg = smart_truncate(raw_weather, MESHCORE_MSG_LIMIT)
            else:
                weather_msg = raw_weather

            result = await mesh.commands.send_chan_msg(chan, weather_msg)
            if result.type == EventType.ERROR:
                print("Error sending weather reply:", result.payload)
            else:
                print(f"Weather reply sent on CH{chan} (len={len(weather_msg)}): {weather_msg}")
            await asyncio.sleep(1)  # Extra delay to ensure message is transmitted
            return

        # ==========================================
        # FORECAST COMMAND HANDLING (works on any channel, requires bot tag)
        # ==========================================
        forecast_idx = t.find("!forecast")
        if forecast_idx != -1 and bot_tagged:
            # Extract location (if provided) after !forecast
            after_cmd = text[forecast_idx + len("!forecast"):].strip()
            location = after_cmd if after_cmd else ""

            print(f"Forecast command detected on CH{chan} from {src} ({user_id}), location={location!r}")

            forecast_data = await get_forecast_data(session, location)

            # Check for error and retry once
            is_error = False
            if not forecast_data:
                is_error = True
            elif isinstance(forecast_data, dict) and "error" in forecast_data:
                error_type = forecast_data.get("error", "unknown")
                if error_type in ["timeout", "connection"]:
                    is_error = True

            if is_error:
                # Send retry message
                retry_msg = "Timeout, retrying, one moment please"
                await mesh.commands.send_chan_msg(chan, retry_msg)
                await asyncio.sleep(2)  # Brief pause before retry

                # Retry the request
                forecast_data = await get_forecast_data(session, location)

            if not forecast_data:
                await mesh.commands.send_chan_msg(chan, "Error: Forecast unavailable. Please try again.")
                return

            # Check for error in forecast_data after retry
            if isinstance(forecast_data, dict) and "error" in forecast_data:
                error_type = forecast_data.get("error", "unknown")
                if error_type == "timeout":
                    error_msg = "Error: Forecast request timed out. Please try again."
                elif error_type == "connection":
                    error_msg = "Error: Connection failed. Please try again."
                else:
                    error_msg = "Error: Forecast unavailable. Please try again."

                await mesh.commands.send_chan_msg(chan, error_msg)
                return

            # Message 1: 3 hours from now
            msg1 = forecast_data.get("forecast_3h", "3h forecast unavailable")
            if len(msg1) > MESHCORE_MSG_LIMIT:
                msg1 = smart_truncate(msg1, MESHCORE_MSG_LIMIT)

            result = await mesh.commands.send_chan_msg(chan, msg1)
            if result.type == EventType.ERROR:
                print("Error sending forecast msg 1:", result.payload)
            else:
                print(f"Forecast msg 1 sent on CH{chan} (len={len(msg1)}): {msg1}")

            # Wait before sending next message
            await asyncio.sleep(CHUNK_DELAY_SECONDS)

            # Message 2: Tomorrow's forecast
            msg2 = forecast_data.get("forecast_tomorrow", "Tomorrow forecast unavailable")
            if len(msg2) > MESHCORE_MSG_LIMIT:
                msg2 = smart_truncate(msg2, MESHCORE_MSG_LIMIT)

            result = await mesh.commands.send_chan_msg(chan, msg2)
            if result.type == EventType.ERROR:
                print("Error sending forecast msg 2:", result.payload)
            else:
                print(f"Forecast msg 2 sent on CH{chan} (len={len(msg2)}): {msg2}")

            # Wait before sending next message
            await asyncio.sleep(CHUNK_DELAY_SECONDS)

            # Message 3: Warnings/watches - use same logic as !warn command
            await asyncio.sleep(CHUNK_DELAY_SECONDS)
            
            alerts = await fetch_canadian_weather_alerts(session, location)
            if not alerts:
                reply = f"No active weather alerts for {location or 'this area'}."
                for chunk in chunk_for_mesh(reply):
                    result = await mesh.commands.send_chan_msg(chan, chunk)
                    if result.type == EventType.ERROR:
                        print(f"[FORECAST/WARNINGS] Error sending chunk: {result.payload}")
                    await asyncio.sleep(CHUNK_DELAY_SECONDS)
                return

            # Cap the number of alerts we actually push over MeshCore
            max_alerts = 5
            for alert_idx, alert in enumerate(alerts[:max_alerts], 1):
                # Use AI to create a natural summary
                try:
                    summary = await summarize_alert_with_ai(session, alert, location)
                except Exception as e:
                    print(f"[FORECAST/WARNINGS] Error getting AI summary: {e}")
                    # Fallback to manual summary
                    summary = summarize_alert_for_mesh(alert, location)
                
                if not summary or not summary.strip():
                    continue
                
                # Use same chunking logic as !ai+ - let chunk_for_mesh handle splitting naturally
                chunks = list(chunk_for_mesh(summary))
                total = len(chunks)
                
                if total == 0:
                    continue
                
                for i, chunk in enumerate(chunks, start=1):
                    prefix = f"[{i}] " if total > 1 else ""
                    msg_text = prefix + chunk
                    
                    # Safety check: if still over limit after prefix, truncate (shouldn't happen with proper chunking)
                    if len(msg_text) > MESHCORE_MSG_LIMIT:
                        msg_text = msg_text[:MESHCORE_MSG_LIMIT]
                    
                    result = await mesh.commands.send_chan_msg(chan, msg_text)
                    if result.type == EventType.ERROR:
                        print(f"[FORECAST/WARNINGS] Error sending chunk {i}: {result.payload}")
                        break
                    
                    if i < total:
                        await asyncio.sleep(CHUNK_DELAY_SECONDS)
                
                # Add delay between different alerts
                if alert_idx < len(alerts[:max_alerts]):
                    await asyncio.sleep(CHUNK_DELAY_SECONDS)

            if len(alerts) > max_alerts:
                extra = f"...and {len(alerts) - max_alerts} more alerts for this area."
                for chunk in chunk_for_mesh(extra):
                    result = await mesh.commands.send_chan_msg(chan, chunk)
                    if result.type == EventType.ERROR:
                        print(f"[FORECAST/WARNINGS] Error sending chunk: {result.payload}")
                        break
                    await asyncio.sleep(CHUNK_DELAY_SECONDS)

            return

        # ==========================================
        # SUNSHINE COMMAND HANDLING (works on any channel, requires bot tag)
        # ==========================================
        sunshine_idx = t.find("!sunshine")
        if sunshine_idx != -1 and bot_tagged:
            # Extract location (if provided) after !sunshine
            after_cmd = text[sunshine_idx + len("!sunshine"):].strip()
            location = after_cmd if after_cmd else ""

            print(f"Sunshine command detected on CH{chan} from {src} ({user_id}), location={location!r}")

            raw_sunshine = await get_sunshine(session, location)

            # Check if it's an error message (timeout or connection error), retry once
            is_error = (raw_sunshine.startswith("Sunshine: timeout") or
                       raw_sunshine.startswith("Sunshine: connection") or
                       raw_sunshine.startswith("Sunshine: SSL"))

            if is_error:
                # Send retry message
                retry_msg = "Timeout, retrying, one moment please"
                await mesh.commands.send_chan_msg(chan, retry_msg)
                await asyncio.sleep(2)  # Brief pause before retry

                # Retry the request
                raw_sunshine = await get_sunshine(session, location)

            # Check if it's still an error message after retry
            if (raw_sunshine.startswith("Sunshine: timeout") or
                raw_sunshine.startswith("Sunshine: connection") or
                raw_sunshine.startswith("Sunshine: SSL") or
                raw_sunshine.startswith("Sunshine error:") or
                raw_sunshine.startswith("Sunshine data unavailable")):
                # It's already an error message, but make it more user-friendly
                if "timeout" in raw_sunshine.lower() or "timed out" in raw_sunshine.lower():
                    sunshine_msg = "Error: Sunshine request timed out. Please try again."
                elif "connection" in raw_sunshine.lower() or "failed" in raw_sunshine.lower() or "SSL" in raw_sunshine:
                    sunshine_msg = "Error: Connection failed. Please try again."
                else:
                    sunshine_msg = "Error: Sunshine data unavailable. Please try again."
            else:
                # Normal response - ensure it fits within limit
                if len(raw_sunshine) > MESHCORE_MSG_LIMIT:
                    sunshine_msg = smart_truncate(raw_sunshine, MESHCORE_MSG_LIMIT)
                else:
                    sunshine_msg = raw_sunshine

            result = await mesh.commands.send_chan_msg(chan, sunshine_msg)
            if result.type == EventType.ERROR:
                print("Error sending sunshine reply:", result.payload)
            else:
                print(f"Sunshine reply sent on CH{chan} (len={len(sunshine_msg)}): {sunshine_msg}")
            return

        # ==========================================
        # WARN COMMAND HANDLING (works on any channel, requires bot tag)
        # ==========================================
        warnings_idx = t.find("!warn")
        if warnings_idx != -1 and bot_tagged:
            # Extract location (if provided) after !warn
            after_cmd = text[warnings_idx + len("!warn"):].strip()
            location = after_cmd if after_cmd else None
            if not location:
                location = None

            print(
                f"Warn command detected on CH{chan} from {src} ({user_id}), "
                f"location='{location}'"
            )

            alerts = await fetch_canadian_weather_alerts(session, location)
            if not alerts:
                reply = f"No active weather alerts for {location or 'this area'}."
                for chunk in chunk_for_mesh(reply):
                    result = await mesh.commands.send_chan_msg(chan, chunk)
                    if result.type == EventType.ERROR:
                        print(f"[WEATHER ALERTS] Error sending chunk: {result.payload}")
                    await asyncio.sleep(CHUNK_DELAY_SECONDS)
                await asyncio.sleep(1)
                return

            # Cap the number of alerts we actually push over MeshCore
            max_alerts = 5
            print(f"[WEATHER ALERTS] Processing {len(alerts[:max_alerts])} alert(s)")
            for alert_idx, alert in enumerate(alerts[:max_alerts], 1):
                print(f"[WEATHER ALERTS] Processing alert {alert_idx}/{len(alerts[:max_alerts])}")
                # Use AI to create a natural summary
                try:
                    summary = await summarize_alert_with_ai(session, alert, location)
                    print(f"[WEATHER ALERTS] Got summary (len={len(summary)}): {summary[:100]}...")
                except Exception as e:
                    print(f"[WEATHER ALERTS] Error getting AI summary: {e}")
                    import traceback
                    traceback.print_exc()
                    # Fallback to manual summary
                    summary = summarize_alert_for_mesh(alert, location)
                
                if not summary or not summary.strip():
                    print(f"[WEATHER ALERTS] Warning: Empty summary for alert {alert_idx}, skipping")
                    continue
                
                # Use same chunking logic as !ai+ - let chunk_for_mesh handle splitting naturally
                chunks = list(chunk_for_mesh(summary))
                total = len(chunks)
                print(f"[WEATHER ALERTS] Split into {total} chunk(s)")
                
                if total == 0:
                    print(f"[WEATHER ALERTS] Warning: No chunks generated from summary, skipping")
                    continue
                
                for i, chunk in enumerate(chunks, start=1):
                    prefix = f"[{i}] " if total > 1 else ""
                    # Calculate available space after prefix (same logic as !ai)
                    available_space = MESHCORE_MSG_LIMIT - len(prefix)
                    
                    # Truncate chunk if needed before adding prefix (preserves prefix, uses smart_truncate like !ai)
                    if len(chunk) > available_space:
                        print(f"[WEATHER ALERTS] Warning: Chunk {i} exceeds available space ({len(chunk)} > {available_space}), applying smart_truncate")
                        chunk = smart_truncate(chunk, available_space)
                    
                    msg_text = prefix + chunk
                    
                    # Final safety check: if still over limit (shouldn't happen), apply smart_truncate to entire message
                    if len(msg_text) > MESHCORE_MSG_LIMIT:
                        print(f"[WEATHER ALERTS] Warning: Final message {i} still exceeds limit ({len(msg_text)}), applying smart_truncate")
                        msg_text = smart_truncate(msg_text, MESHCORE_MSG_LIMIT)
                    
                    result = await mesh.commands.send_chan_msg(chan, msg_text)
                    if result.type == EventType.ERROR:
                        print(f"[WEATHER ALERTS] Error sending chunk {i}: {result.payload}")
                        break
                    else:
                        print(f"[WEATHER ALERTS] Sent chunk {i}/{total} (len={len(msg_text)})")
                    
                    if i < total:
                        await asyncio.sleep(CHUNK_DELAY_SECONDS)
                
                # Add delay between different alerts
                if alert_idx < len(alerts[:max_alerts]):
                    await asyncio.sleep(CHUNK_DELAY_SECONDS)

            if len(alerts) > max_alerts:
                extra = f"...and {len(alerts) - max_alerts} more alerts for this area."
                for chunk in chunk_for_mesh(extra):
                    result = await mesh.commands.send_chan_msg(chan, chunk)
                    if result.type == EventType.ERROR:
                        print(f"[WEATHER ALERTS] Error sending chunk: {result.payload}")
                        break
                    await asyncio.sleep(CHUNK_DELAY_SECONDS)

            print(f"[WEATHER ALERTS] Sent {len(alerts)} alert(s) for {location}")
            await asyncio.sleep(1)
            return

        # ==========================================
        # AUDIT ALERTS COMMAND (hidden debug function, requires bot tag)
        # ==========================================
        audit_idx = t.find("!audit_alerts")
        if audit_idx != -1 and bot_tagged:
            print(f"Audit alerts command detected on CH{chan} from {src} ({user_id})")

            try:
                # Gather audit information
                audit_parts = []

                # Check SEEN_ALERTS status
                audit_parts.append(f"📊 Alerts System Audit")
                audit_parts.append(f"Seen alerts cache: {len(SEEN_ALERTS)} entries")

                # Test fetch for Ottawa
                audit_parts.append("Testing fetch for Ottawa...")
                test_alerts = await fetch_canadian_weather_alerts(session, "Ottawa")
                audit_parts.append(f"Ottawa alerts found: {len(test_alerts)}")

                if test_alerts:
                    # Show sample alert (now a dict)
                    sample = test_alerts[0]
                    audit_parts.append(f"Sample alert: {sample.get('event', 'N/A')} - {sample.get('area', 'N/A')}")

                # Test fetch for Toronto
                audit_parts.append("Testing fetch for Toronto...")
                test_toronto = await fetch_canadian_weather_alerts(session, "Toronto")
                audit_parts.append(f"Toronto alerts found: {len(test_toronto)}")

                # Available locations
                locations = ", ".join(sorted(LOCATION_KEYWORDS.keys()))
                audit_parts.append(f"Supported locations: {locations}")

                msg = "\n".join(audit_parts)

                # Split into chunks if too long
                if len(msg) > MESHCORE_MSG_LIMIT:
                    chunks = chunk_for_mesh(msg, MESHCORE_MSG_LIMIT)
                    for chunk in chunks:
                        result = await mesh.commands.send_chan_msg(chan, chunk)
                        if result.type == EventType.ERROR:
                            print(f"Error sending audit chunk: {result.payload}")
                        await asyncio.sleep(1)
                else:
                    result = await mesh.commands.send_chan_msg(chan, msg)
                    if result.type == EventType.ERROR:
                        print("Error sending audit reply:", result.payload)
                    else:
                        print(f"Audit reply sent on CH{chan}")
            except Exception as e:
                error_msg = f"Audit error: {str(e)[:50]}"
                await mesh.commands.send_chan_msg(chan, error_msg)
                print(f"Error in audit command: {e}")
                import traceback
                traceback.print_exc()

            await asyncio.sleep(1)
            return

        # ==========================================
        # NEWS COMMAND HANDLING (works on any channel, requires bot tag)
        # ==========================================
        news_idx = t.find("!news")
        if news_idx != -1 and bot_tagged:
            # Extract location and number of headlines after !news
            after_cmd = text[news_idx + len("!news"):].strip()
            num_headlines = 3  # Default to 3 headlines
            location = ""

            if after_cmd:
                # Parse: could be "3", "Ottawa", "Ottawa 5", "5 Ottawa", etc.
                parts = after_cmd.split()

                # Try to find a number
                for part in parts:
                    try:
                        num = int(part)
                        if 1 <= num <= 5:
                            num_headlines = num
                            # Remove number from parts
                            parts = [p for p in parts if p != part]
                            break
                    except:
                        pass

                # Remaining parts are the location
                if parts:
                    location = " ".join(parts)

            print(f"News command detected on CH{chan} from {src} ({user_id}), location={location!r}, num_headlines={num_headlines}")

            location_display = location if location else "general"

            news_result = await get_ap_news(session, num_headlines, location)

            # news_result is now a tuple: (headlines_list, label)
            headlines, label = news_result if isinstance(news_result, tuple) else ([], "📰 AP News")

            # Check if we got headlines
            if not headlines:
                # Retry once if we got no headlines
                retry_msg = "Timeout, retrying, one moment please"
                await mesh.commands.send_chan_msg(chan, retry_msg)
                await asyncio.sleep(2)  # Brief pause before retry

                # Retry the request
                news_result = await get_ap_news(session, num_headlines)
                headlines, label = news_result if isinstance(news_result, tuple) else ([], "📰 AP News")

            if not headlines:
                error_msg = f"{label}: Unable to fetch headlines"
                await mesh.commands.send_chan_msg(chan, error_msg)
                return

            # Send each headline as a separate message
            for i, headline in enumerate(headlines, 1):
                # Format: [1/3] 📰 AP News: Headline text
                prefix = f"[{i}/{len(headlines)}] {label}: "
                news_msg = prefix + headline

                # Ensure it fits within limit
                if len(news_msg) > MESHCORE_MSG_LIMIT:
                    # Truncate headline to fit
                    max_headline_len = MESHCORE_MSG_LIMIT - len(prefix) - 3
                    headline = headline[:max_headline_len] + "..."
                    news_msg = prefix + headline

                result = await mesh.commands.send_chan_msg(chan, news_msg)
                if result.type == EventType.ERROR:
                    print(f"Error sending news msg {i}:", result.payload)
                else:
                    print(f"News msg {i} sent on CH{chan} (len={len(news_msg)}): {news_msg}")

                # Wait before sending next message (except for the last one)
                if i < len(headlines):
                    await asyncio.sleep(CHUNK_DELAY_SECONDS)

            return

        # ==========================================
        # LLM COMMAND HANDLING (works on any channel)
        # ==========================================
        llm_cmd_idx = -1
        llm_cmd_name = None

        ai_idx = t.find("!ai")
        llm_idx = t.find("!llm")

        if ai_idx != -1:
            llm_cmd_idx = ai_idx
            llm_cmd_name = "!ai"
        if llm_idx != -1 and (llm_cmd_idx == -1 or llm_idx < llm_cmd_idx):
            llm_cmd_idx = llm_idx
            llm_cmd_name = "!llm"

        if llm_cmd_idx != -1 and bot_tagged:
            # Determine if this is the "+" (full / multi-chunk) variant
            cmd_end = llm_cmd_idx + len(llm_cmd_name)
            plus_mode = False
            if cmd_end < len(t) and t[cmd_end] == "+":
                plus_mode = True
                cmd_end += 1  # skip the '+'

            # Extract query text after the command (+ optional) e.g. "... !ai+ what is this"
            after_cmd = text[cmd_end:].lstrip(" :")
            query = after_cmd.strip()

            if not query:
                usage = "Usage: !ai your question here (use !ai+ for longer answers)"
                await mesh.commands.send_chan_msg(chan, usage)
                return
            else:
                # Simple heuristic: detect obviously multi-step / multi-part questions
                lower_q = query.lower()
                num_qmarks = query.count("?")
                is_multistep = (
                    num_qmarks >= 2
                    or (" and " in lower_q and len(query) > 80)
                    or (" then " in lower_q and len(query) > 80)
                )

                mode_str = "long" if plus_mode else "short"
                print(
                    f"LLM command ({mode_str}) detected on CH{chan} from {src} ({user_id}), "
                    f"is_multistep={is_multistep}, query={query!r}"
                )

                await mesh.commands.send_chan_msg(
                    chan,
                    "🤖 Thinking with local LLM... I am a souless clanker, don't believe everything I say."
                )

                # Pull previous context for this user (if any)
                user_history = get_history_for_user(user_id)

                # Auto-detect weather intent and fetch data if needed
                enhanced_query = query
                is_weather, location = detect_weather_intent(query)

                if is_weather:
                    print(f"Auto-detected weather query, fetching for location: {location!r}")
                    weather_data = await get_weather(session, location)

                    # If weather fetch was successful (doesn't start with error indicators), return it directly
                    if weather_data and not weather_data.startswith(("Weather:", "Weather error:", "Weather unavailable")):
                        result = await mesh.commands.send_chan_msg(chan, weather_data)
                        if result.type == EventType.ERROR:
                            print("Error sending weather reply:", result.payload)
                        else:
                            print(f"Weather reply sent on CH{chan} (len={len(weather_data)}): {weather_data}")

                        # Update conversational history
                        append_history(user_id, "user", query)
                        append_history(user_id, "assistant", weather_data)
                        return

                    # If weather fetch failed, pass error to LLM for handling
                    enhanced_query = f"{query}\n\n[Weather fetch failed: {weather_data}]"

                # Short single-message mode: !ai / !llm
                if not plus_mode:
                    # Step 1: get a full answer (no length constraints), with user-specific history
                    raw_full = await query_lmstudio(
                        session,
                        enhanced_query,
                        history=user_history,
                        user_id=user_id,
                    )
                    full_answer = strip_think_blocks(raw_full)

                    if not full_answer:
                        full_answer = "LLM error: no visible answer content (only internal thinking)."

                    # If it already fits, just send it
                    if len(full_answer) <= MESHCORE_MSG_LIMIT:
                        result = await mesh.commands.send_chan_msg(chan, full_answer)
                        if result.type == EventType.ERROR:
                            print("Error sending short LLM reply:", result.payload)
                        else:
                            print(
                                f"Short LLM reply sent on CH{chan} (len={len(full_answer)}):",
                                full_answer.replace("\n", " | ")
                            )

                        # Update conversational history (if not an error)
                        if not full_answer.startswith("LLM error:"):
                            append_history(user_id, "user", query)
                            append_history(user_id, "assistant", full_answer)

                        return

                    # Step 2: ask LLM to rewrite/compress to <= 140 chars, trying to avoid truncation
                    short_answer_before = None
                    short_answer = await make_short_answer(
                        session,
                        full_answer,
                        char_limit=MESHCORE_MSG_LIMIT,
                        is_multistep=is_multistep,
                    )

                    # Track if truncation was needed - check before final smart_truncate
                    was_truncated = False

                    # Final safety: if still over, smart truncate
                    if len(short_answer) > MESHCORE_MSG_LIMIT:
                        print(
                            f"Short LLM answer still too long after summarization (len={len(short_answer)}), "
                            "applying smart_truncate as safety net."
                        )
                        short_answer_before = short_answer
                        short_answer = smart_truncate(short_answer, MESHCORE_MSG_LIMIT)
                        was_truncated = True

                    # Also check if truncation happened in make_short_answer (indicated by ellipsis at end)
                    if not was_truncated and len(full_answer) > MESHCORE_MSG_LIMIT:
                        # Check if answer ends with truncation indicators (ellipsis from smart_truncate)
                        trimmed_answer = short_answer.rstrip()
                        if trimmed_answer.endswith("…") or trimmed_answer.endswith("..."):
                            # Only consider it truncated if original was significantly longer
                            if len(full_answer) > len(short_answer) + 20:  # Original was much longer
                                was_truncated = True

                    result = await mesh.commands.send_chan_msg(chan, short_answer)
                    if result.type == EventType.ERROR:
                        print("Error sending summarized short LLM reply:", result.payload)
                    else:
                        print(
                            f"Summarized short LLM reply sent on CH{chan} (len={len(short_answer)}):",
                            short_answer.replace("\n", " | ")
                        )

                    # If the answer was truncated, send a follow-up suggesting !ai+
                    if was_truncated:
                        await asyncio.sleep(CHUNK_DELAY_SECONDS)
                        suggestion_msg = "Answer truncated. Use !ai+ for full response."
                        if len(suggestion_msg) > MESHCORE_MSG_LIMIT:
                            suggestion_msg = smart_truncate(suggestion_msg, MESHCORE_MSG_LIMIT)

                        result = await mesh.commands.send_chan_msg(chan, suggestion_msg)
                        if result.type == EventType.ERROR:
                            print("Error sending truncation suggestion:", result.payload)
                        else:
                            print(f"Truncation suggestion sent on CH{chan}")

                    # Update conversational history (if not an error)
                    if not full_answer.startswith("LLM error:"):
                        append_history(user_id, "user", query)
                        # Store the richer full answer for context, not just the compressed one
                        append_history(user_id, "assistant", full_answer)

                    return

                # Full multi-chunk mode: !ai+ / !llm+
                raw_full = await query_lmstudio(
                    session,
                    enhanced_query,
                    history=user_history,
                    user_id=user_id,
                )
                llm_answer = strip_think_blocks(raw_full)
                if not llm_answer:
                    llm_answer = "LLM error: no visible answer content (only internal thinking)."

                chunks = list(chunk_for_mesh(llm_answer))
                total = len(chunks)

                for i, chunk in enumerate(chunks, start=1):
                    prefix = f"[{i}] " if total > 1 else ""
                    msg_text = prefix + chunk

                    if len(msg_text) > MESHCORE_MSG_LIMIT:
                        msg_text = msg_text[:MESHCORE_MSG_LIMIT]

                    result = await mesh.commands.send_chan_msg(chan, msg_text)
                    if result.type == EventType.ERROR:
                        print("Error sending LLM reply chunk:", result.payload)
                    else:
                        print(
                            f"LLM reply chunk sent on CH{chan} (len={len(msg_text)}):",
                            msg_text.replace("\n", " | ")
                        )

                    if i < total:
                        await asyncio.sleep(CHUNK_DELAY_SECONDS)

                # Update conversational history (if not an error)
                if not llm_answer.startswith("LLM error:"):
                    append_history(user_id, "user", query)
                    append_history(user_id, "assistant", llm_answer)

                return  # done handling LLM for this message

        # ==========================================
        # Testing Channel (CH2) logic - requires bot tag
        # ==========================================
        if chan == TESTING_CHAN:
            # Commands require bot tag
            if not bot_tagged and any(cmd in t for cmd in ["!echo", "!ping", "!help"]):
                return

            echo_idx = t.find("!echo")
            ping_idx = t.find("!ping")
            help_idx = t.find("!help")

            if echo_idx != -1 and bot_tagged:
                after = text[echo_idx + len("!echo"):].strip()
                payload = after if after else "(nothing to echo)"
                await mesh.commands.send_chan_msg(TESTING_CHAN, f"[echo] {payload}")
                return

            if ping_idx != -1 and bot_tagged:
                await mesh.commands.send_chan_msg(TESTING_CHAN, "pong (from Testing Channel)")
                return

            if help_idx != -1 and bot_tagged:
                # Check if specific command help requested
                after_help = text[help_idx + len("!help"):].strip()
                if after_help:
                    # Get help for specific command
                    help_text = get_command_help(after_help)
                    if help_text:
                        await send_help_message(mesh, TESTING_CHAN, help_text)
                    else:
                        await mesh.commands.send_chan_msg(
                            TESTING_CHAN,
                            f"Unknown command: {after_help}. Use !help for full list."
                        )
                else:
                    # General help - prompt for specific command
                    help_text = (
                        "📖 Help: Try !help [command]\n"
                        "Examples: !help weather, !help news, !help forecast, !help sunshine, !help ai"
                    )
                    await send_help_message(mesh, TESTING_CHAN, help_text)
                return

            # If bot is tagged but no recognized command, try smart detection
            if bot_tagged and not any(cmd in t for cmd in ["!echo", "!ping", "!help", "!weather", "!forecast", "!sunshine", "!news", "!ai", "!llm", "!forgetme", "!routes", "!routedebug"]):
                # Try to detect command from keywords
                detected_cmd, params = detect_command_from_keywords(text)

                if detected_cmd == "weather":
                    # Send friendly message and execute weather command
                    friendly_msg = f"@{user_id} I think you meant to ask for !weather"
                    if len(friendly_msg) > MESHCORE_MSG_LIMIT:
                        friendly_msg = smart_truncate(friendly_msg, MESHCORE_MSG_LIMIT)
                    await mesh.commands.send_chan_msg(TESTING_CHAN, friendly_msg)
                    await asyncio.sleep(1)

                    # Default to Ottawa if no location extracted or if location looks invalid
                    location = params.strip() if params and params.strip() else ""
                    # Clean location - if it contains bot tags or common words, default to Ottawa
                    if location and ("@" in location.lower() or "inuredbot" in location.lower() or len(location) < 2):
                        location = "Ottawa"
                    elif not location:
                        location = "Ottawa"

                    # Execute weather command
                    print(f"[SMART DETECT] Executing weather for location: {location!r}")
                    try:
                        raw_weather = await get_weather(session, location)
                        # If weather fetch failed, retry with Ottawa as default
                        if raw_weather.startswith("Weather:") and ("timeout" in raw_weather or "connection" in raw_weather or "error" in raw_weather.lower()):
                            print(f"[SMART DETECT] Weather fetch failed, retrying with Ottawa...")
                            raw_weather = await get_weather(session, "Ottawa")

                        if len(raw_weather) > MESHCORE_MSG_LIMIT:
                            weather_msg = smart_truncate(raw_weather, MESHCORE_MSG_LIMIT)
                        else:
                            weather_msg = raw_weather
                        result = await mesh.commands.send_chan_msg(TESTING_CHAN, weather_msg)
                        if result.type == EventType.ERROR:
                            print(f"[SMART DETECT] Error sending weather: {result.payload}")
                        else:
                            print(f"[SMART DETECT] Weather sent successfully: {weather_msg[:50]}...")
                    except Exception as e:
                        print(f"[SMART DETECT] Exception executing weather: {e}")
                        import traceback
                        traceback.print_exc()
                    return
                elif detected_cmd == "forecast":
                    friendly_msg = f"@{user_id} I think you meant to ask for !forecast"
                    if len(friendly_msg) > MESHCORE_MSG_LIMIT:
                        friendly_msg = smart_truncate(friendly_msg, MESHCORE_MSG_LIMIT)
                    await mesh.commands.send_chan_msg(TESTING_CHAN, friendly_msg)
                    await asyncio.sleep(1)
                    # Forecast command will be handled by existing forecast handler if we trigger it
                    # For now, just show help
                    help_text = "📖 Use !forecast [location] for weather forecast"
                    await send_help_message(mesh, TESTING_CHAN, help_text)
                    return
                elif detected_cmd == "sunshine":
                    friendly_msg = f"@{user_id} I think you meant to ask for !sunshine"
                    if len(friendly_msg) > MESHCORE_MSG_LIMIT:
                        friendly_msg = smart_truncate(friendly_msg, MESHCORE_MSG_LIMIT)
                    await mesh.commands.send_chan_msg(TESTING_CHAN, friendly_msg)
                    await asyncio.sleep(1)
                    help_text = "📖 Use !sunshine [location] for solar panel info"
                    await send_help_message(mesh, TESTING_CHAN, help_text)
                    return
                elif detected_cmd == "news":
                    friendly_msg = f"@{user_id} I think you meant to ask for !news"
                    if len(friendly_msg) > MESHCORE_MSG_LIMIT:
                        friendly_msg = smart_truncate(friendly_msg, MESHCORE_MSG_LIMIT)
                    await mesh.commands.send_chan_msg(TESTING_CHAN, friendly_msg)
                    await asyncio.sleep(1)
                    help_text = "📖 Use !news [location] [num] for news headlines"
                    await send_help_message(mesh, TESTING_CHAN, help_text)
                    return
                elif detected_cmd == "ai":
                    friendly_msg = f"@{user_id} I think you meant to ask for !ai"
                    if len(friendly_msg) > MESHCORE_MSG_LIMIT:
                        friendly_msg = smart_truncate(friendly_msg, MESHCORE_MSG_LIMIT)
                    await mesh.commands.send_chan_msg(TESTING_CHAN, friendly_msg)
                    await asyncio.sleep(1)
                    help_text = "📖 Use !ai [question] or !ai+ [question] to ask the LLM"
                    await send_help_message(mesh, TESTING_CHAN, help_text)
                    return

                # No keyword detected, show help
                help_text = (
                    "📖 Help: Try !help [command]\n"
                    "Examples: !help weather, !help news, !help forecast, !help sunshine, !help ai"
                )
                await send_help_message(mesh, TESTING_CHAN, help_text)
                return

            # Ignore all other messages on CH2
            return

        # ==========================================
        # Main CadCan Channel (CH1) logic - requires bot tag for system commands
        # ==========================================

        # Check if there's a system command but bot isn't tagged
        system_commands = ["!stats", "!temp", "!cpu", "!ram", "!disk", "!uptime", "!ip", "!ping", "!help"]
        has_system_cmd = any(cmd in t for cmd in system_commands)
        if has_system_cmd and not bot_tagged:
            return  # Ignore system commands that don't tag the bot

        # ---- SYSTEM COMMANDS ----
        if "!stats" in t and bot_tagged:
            reply = (
                "📊 System Stats:\n"
                f"• Temp: {get_cpu_temp()}\n"
                f"• CPU Load: {get_cpu_load()}\n"
                f"• RAM: {get_ram_usage()}\n"
                f"• Disk: {get_disk_usage()}\n"
                f"• Uptime: {get_uptime()}\n"
                f"• IP: {get_ip()}"
            )
        elif "!temp" in t and bot_tagged:
            reply = f"CPU Temp: {get_cpu_temp()}"
        elif "!cpu" in t and bot_tagged:
            reply = f"CPU Load: {get_cpu_load()}"
        elif "!ram" in t and bot_tagged:
            reply = f"RAM Usage: {get_ram_usage()}"
        elif "!disk" in t and bot_tagged:
            reply = f"Disk Usage: {get_disk_usage()}"
        elif "!uptime" in t and bot_tagged:
            reply = f"Uptime: {get_uptime()}"
        elif "!ip" in t and bot_tagged:
            reply = f"IP Address: {get_ip()}"
        elif "!ping" in t and bot_tagged:
            reply = "pong from PiBot 🐍"
        elif "!help" in t and bot_tagged:
            # Check if specific command help requested
            help_idx = t.find("!help")
            after_help = text[help_idx + len("!help"):].strip()

            if after_help:
                # Get help for specific command
                help_text = get_command_help(after_help)
                if help_text:
                    await send_help_message(mesh, CADCAN_CHAN, help_text)
                else:
                    await mesh.commands.send_chan_msg(
                        CADCAN_CHAN,
                        f"Unknown command: {after_help}. Use !help for full list."
                    )
            else:
                # General help - prompt for specific command
                help_text = (
                    "📖 Help: Try !help [command]\n"
                    "Examples: !help weather, !help news, !help forecast, !help sunshine, !help ai, !help stats"
                )
                await send_help_message(mesh, CADCAN_CHAN, help_text)
            return

        # If bot is tagged but no recognized command, try smart detection
        if bot_tagged and not any(cmd in t for cmd in ["!weather", "!forecast", "!sunshine", "!news", "!ai", "!llm", "!forgetme", "!stats", "!temp", "!cpu", "!ram", "!disk", "!uptime", "!ip", "!ping", "!help", "!routes", "!routedebug"]):
            # Try to detect command from keywords
            detected_cmd, params = detect_command_from_keywords(text)
            print(f"[SMART DETECT] CH{chan} - detected_cmd={detected_cmd}, params={params!r}")

            if detected_cmd == "weather":
                # Send friendly message and execute weather command
                friendly_msg = f"@{user_id} I think you meant to ask for !weather"
                if len(friendly_msg) > MESHCORE_MSG_LIMIT:
                    friendly_msg = smart_truncate(friendly_msg, MESHCORE_MSG_LIMIT)
                await mesh.commands.send_chan_msg(CADCAN_CHAN, friendly_msg)
                await asyncio.sleep(1)

                # Default to Ottawa if no location extracted or if location looks invalid
                location = params.strip() if params and params.strip() else ""
                # Clean location - if it contains bot tags or common words, default to Ottawa
                if location and ("@" in location.lower() or "inuredbot" in location.lower() or len(location) < 2):
                    location = "Ottawa"
                elif not location:
                    location = "Ottawa"

                # Execute weather command
                print(f"[SMART DETECT] Executing weather for location: {location!r}")
                try:
                    raw_weather = await get_weather(session, location)
                    # If weather fetch failed, retry with Ottawa as default
                    if raw_weather.startswith("Weather:") and ("timeout" in raw_weather or "connection" in raw_weather or "error" in raw_weather.lower()):
                        print(f"[SMART DETECT] Weather fetch failed, retrying with Ottawa...")
                        raw_weather = await get_weather(session, "Ottawa")

                    if len(raw_weather) > MESHCORE_MSG_LIMIT:
                        weather_msg = smart_truncate(raw_weather, MESHCORE_MSG_LIMIT)
                    else:
                        weather_msg = raw_weather
                    result = await mesh.commands.send_chan_msg(CADCAN_CHAN, weather_msg)
                    if result.type == EventType.ERROR:
                        print(f"[SMART DETECT] Error sending weather: {result.payload}")
                    else:
                        print(f"[SMART DETECT] Weather sent successfully: {weather_msg[:50]}...")
                except Exception as e:
                    print(f"[SMART DETECT] Exception executing weather: {e}")
                    import traceback
                    traceback.print_exc()
                return
            elif detected_cmd == "forecast":
                friendly_msg = f"@{user_id} I think you meant to ask for !forecast"
                if len(friendly_msg) > MESHCORE_MSG_LIMIT:
                    friendly_msg = smart_truncate(friendly_msg, MESHCORE_MSG_LIMIT)
                await mesh.commands.send_chan_msg(CADCAN_CHAN, friendly_msg)
                await asyncio.sleep(1)
                help_text = "📖 Use !forecast [location] for weather forecast"
                await send_help_message(mesh, CADCAN_CHAN, help_text)
                return
            elif detected_cmd == "sunshine":
                friendly_msg = f"@{user_id} I think you meant to ask for !sunshine"
                if len(friendly_msg) > MESHCORE_MSG_LIMIT:
                    friendly_msg = smart_truncate(friendly_msg, MESHCORE_MSG_LIMIT)
                await mesh.commands.send_chan_msg(CADCAN_CHAN, friendly_msg)
                await asyncio.sleep(1)
                help_text = "📖 Use !sunshine [location] for solar panel info"
                await send_help_message(mesh, CADCAN_CHAN, help_text)
                return
            elif detected_cmd == "news":
                friendly_msg = f"@{user_id} I think you meant to ask for !news"
                if len(friendly_msg) > MESHCORE_MSG_LIMIT:
                    friendly_msg = smart_truncate(friendly_msg, MESHCORE_MSG_LIMIT)
                await mesh.commands.send_chan_msg(CADCAN_CHAN, friendly_msg)
                await asyncio.sleep(1)
                help_text = "📖 Use !news [location] [num] for news headlines"
                await send_help_message(mesh, CADCAN_CHAN, help_text)
                return
            elif detected_cmd == "ai":
                friendly_msg = f"@{user_id} I think you meant to ask for !ai"
                if len(friendly_msg) > MESHCORE_MSG_LIMIT:
                    friendly_msg = smart_truncate(friendly_msg, MESHCORE_MSG_LIMIT)
                await mesh.commands.send_chan_msg(CADCAN_CHAN, friendly_msg)
                await asyncio.sleep(1)
                help_text = "📖 Use !ai [question] or !ai+ [question] to ask the LLM"
                await send_help_message(mesh, CADCAN_CHAN, help_text)
                return

            # No keyword detected, show help
            help_text = (
                "📖 Help: Try !help [command]\n"
                "Examples: !help weather, !help news, !help forecast, !help sunshine, !help ai, !help stats"
            )
            await send_help_message(mesh, CADCAN_CHAN, help_text)
            return

        # Handle other system commands
        if "!stats" in t and bot_tagged:
            reply = (
                "📊 System Stats:\n"
                f"• Temp: {get_cpu_temp()}\n"
                f"• CPU Load: {get_cpu_load()}\n"
                f"• RAM: {get_ram_usage()}\n"
                f"• Disk: {get_disk_usage()}\n"
                f"• Uptime: {get_uptime()}\n"
                f"• IP: {get_ip()}"
            )
        elif "!temp" in t and bot_tagged:
            reply = f"CPU Temp: {get_cpu_temp()}"
        elif "!cpu" in t and bot_tagged:
            reply = f"CPU Load: {get_cpu_load()}"
        elif "!ram" in t and bot_tagged:
            reply = f"RAM Usage: {get_ram_usage()}"
        elif "!disk" in t and bot_tagged:
            reply = f"Disk Usage: {get_disk_usage()}"
        elif "!uptime" in t and bot_tagged:
            reply = f"Uptime: {get_uptime()}"
        elif "!ip" in t and bot_tagged:
            reply = f"IP Address: {get_ip()}"
        elif "!ping" in t and bot_tagged:
            reply = "pong from PiBot 🐍"
        else:
            reply = None

        if not reply:
            return

        result = await mesh.commands.send_chan_msg(CADCAN_CHAN, reply)
        if result.type == EventType.ERROR:
            print("Error sending reply:", result.payload)
        else:
            print("Reply sent:", reply.replace("\n", " | "))

    # Subscribe to both channels
    mesh.subscribe(
        EventType.CHANNEL_MSG_RECV,
        on_channel_message,
        attribute_filters={"channel_idx": CADCAN_CHAN},
    )
    mesh.subscribe(
        EventType.CHANNEL_MSG_RECV,
        on_channel_message,
        attribute_filters={"channel_idx": TESTING_CHAN},
    )
    # Subscribe to Public channel (CH0) - same handler, centralized routing
    mesh.subscribe(
        EventType.CHANNEL_MSG_RECV,
        on_channel_message,
        attribute_filters={"channel_idx": 0},
    )
    print("[MAIN] Subscribed to channels 0, 1, 2 - centralized route tracking")

    # Subscribe to TRACE_DATA events for full path information with repeater IDs
    async def on_trace_data(event):
        data = event.payload
        print(f"[TRACE_DATA] Received trace event: {data}")
        
        # Use comprehensive path extraction (treat data as message dict)
        hop_ids = extract_path_from_message(data, event=event)
        
        # Debug: show what we got
        if hop_ids:
            print(f"[TRACE_DATA] Extracted path: {hop_ids}")
        else:
            print(f"[TRACE_DATA] No path found in trace data. Available keys: {list(data.keys()) if isinstance(data, dict) else 'N/A'}")
            # Fallback: try to extract manually if extract_path_from_message didn't work
            hops = data.get("path") or data.get("hops") or data.get("route") or data.get("routing_path") or []
            if isinstance(hops, list) and len(hops) >= 2:
                hop_ids = []
                for hop in hops:
                    if isinstance(hop, dict):
                        pk = (hop.get("pubkey_prefix") or 
                              hop.get("key") or 
                              hop.get("node_id") or 
                              hop.get("id") or
                              hop.get("node") or
                              str(hop))
                    else:
                        pk = str(hop)
                    if pk:
                        short_id = pk[:2].upper() if len(pk) >= 2 else pk.upper()
                        hop_ids.append(short_id)
        
        if len(hop_ids) >= 2:
            # Track endpoints (source and destination)
            ROUTE_ENDPOINT_COUNTS[hop_ids[0]] += 1      # source
            ROUTE_ENDPOINT_COUNTS[hop_ids[-1]] += 1     # destination
            
            # Track only transit nodes (exclude first = source, last = destination)
            # This gives us "which nodes are being most utilized in transit"
            for node in hop_ids[1:-1]:
                ROUTE_NODE_COUNTS[node] += 1
            
            # Track edges (A -> B connections)
            for i in range(len(hop_ids) - 1):
                ROUTE_EDGE_COUNTS[(hop_ids[i], hop_ids[i+1])] += 1
            
            # Track full path
            ROUTE_PATH_COUNTS[tuple(hop_ids)] += 1
            
            # Hop distribution
            ROUTE_HOP_DIST[len(hop_ids)] += 1
            
            # Append raw record for offline dataset analysis
            log_route_event(data, hop_ids)
            
            # Persist to disk immediately
            save_route_data()
            
            route_str = "→".join(hop_ids[:-1]) + f"→[{hop_ids[-1]}]"
            transit_count = len(hop_ids) - 2 if len(hop_ids) > 2 else 0
            print(f"[TRACE_DATA] Path: {route_str} ({len(hop_ids)} nodes, {transit_count} transit) - SAVED")
        else:
            print(f"[TRACE_DATA] Not enough nodes in path: {hop_ids}")
    
    mesh.subscribe(EventType.TRACE_DATA, on_trace_data)
    print("[MAIN] Subscribed to TRACE_DATA events for full path tracking")

    await mesh.start_auto_message_fetching()

    # Periodic trace sender to generate TRACE_DATA events (needed to get repeater IDs)
    async def periodic_trace_sender(mesh):
        import random
        await asyncio.sleep(30)  # Wait 30 seconds for mesh to initialize
        
        while True:
            try:
                result = await mesh.commands.get_contacts()
                if result is None or result.type == EventType.ERROR:
                    print("[TRACE_SENDER] No contacts available, waiting...")
                    await asyncio.sleep(600)  # 10 minutes
                    continue
                
                contacts = list(result.payload.values()) if isinstance(result.payload, dict) else []
                if not contacts:
                    print("[TRACE_SENDER] No contacts in list, waiting...")
                    await asyncio.sleep(600)  # 10 minutes
                    continue
                
                # Send trace to a random contact (low frequency to avoid spam)
                contact = random.choice(contacts)
                try:
                    tag = random.randint(0, 0xFFFFFFFF)
                    await mesh.commands.send_trace(
                        auth_code=0,
                        tag=tag,
                        flags=0,
                        path=[contact],
                    )
                    print(f"[TRACE_SENDER] Sent trace to contact, waiting for TRACE_DATA...")
                except Exception as e:
                    print(f"[TRACE_SENDER] Error sending trace: {e}")
                
                # Wait 15 minutes between traces (very low frequency)
                await asyncio.sleep(900)
            except Exception as e:
                print(f"[TRACE_SENDER] Error: {e}")
                await asyncio.sleep(600)
    
    trace_sender_task = asyncio.create_task(periodic_trace_sender(mesh))
    print("[MAIN] Trace sender started (sends trace packets every 15 min to generate TRACE_DATA)")

    # Start weather alerts listener as background task
    alerts_task = asyncio.create_task(weather_alerts_listener(mesh, session, check_interval=120, report_interval=3600))
    print("[MAIN] Weather alerts listener started (checking every 2 minutes, reporting hourly)")

    # Periodic route data save (every 5 minutes)
    async def periodic_save():
        while True:
            await asyncio.sleep(300)  # 5 minutes
            save_route_data()
    
    save_task = asyncio.create_task(periodic_save())
    print("[MAIN] Route data auto-save started (every 5 minutes)")

    try:
        while True:
            await asyncio.sleep(3600)
    finally:
        alerts_task.cancel()
        trace_sender_task.cancel()
        save_task.cancel()
        try:
            await alerts_task
        except asyncio.CancelledError:
            pass
        try:
            await trace_sender_task
        except asyncio.CancelledError:
            pass
        try:
            await save_task
        except asyncio.CancelledError:
            pass
        # Final save before shutdown
        save_route_data()
        await mesh.stop_auto_message_fetching()
        await mesh.disconnect()
        await session.close()

if __name__ == "__main__":
    asyncio.run(main())
    asyncio.run(main())