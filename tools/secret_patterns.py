"""The shared pattern rules behind both secret guards.

`tests/test_no_secrets.py` scans the files that exist now (tracked and untracked);
`tools/check_secret_history.py` scans every commit's diff, so a credential that was committed
and deleted afterwards is still found. The patterns live here so the two cannot drift, and
both report only the file, line and detector name - never the matched text.

Categories, on purpose:
  * credentials: key material and provider token shapes (AWS, GitHub, OpenAI, Anthropic, Slack,
    Google, Hugging Face, Stripe, npm, GitLab, SendGrid, JWT), a credential embedded in a URL, a
    bearer header, and an incoming webhook URL;
  * machine data: a Windows home path, a Unix home path, a backslash drive path, a forward-slash
    drive root, a cloud storage folder (a synced Dropbox or OneDrive account: the account name
    and the folder tree are personal even when no file inside is sensitive), and a private
    network address (a host on someone's LAN);
  * identifiers: an email address, unless it is a documented placeholder or a no-reply
    address of a hosting forge.

`tests/test_no_secrets.py` pins each family against a synthetic shape, so a rule that has never
matched cannot pass for coverage. The ten families added on 2026-11-29 (Hugging Face, Stripe,
npm, GitLab, SendGrid, the two webhook URLs, a credential URL, a bearer header and a private
address) matched nothing in the repository's history when they were added, so the reviewed
history baseline needed no new rows.
"""
import re

SKIP = {".gguf", ".bin", ".npz", ".npy", ".dll", ".exe", ".lib", ".exp", ".so", ".o", ".a",
        ".pyc", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".pdf", ".zip", ".gz", ".xz"}

# Placeholders and documented examples are not credentials.
# `KindiInstallerTest` is the deliberate -AppName/-DistroDir fixture of the documented
# installer run (docs/WINDOWS.md), not a machine layout that leaked into the tree.
ALLOW = re.compile(r"(?i)(?:example|placeholder|your[-_]|none|redacted|choose-a-long-random-string|random-string|KindiInstallerTest|\*\*\*|<[^>]+>)")

# Reserved and no-reply domains: an address here identifies an account, not a person's mailbox.
ALLOWED_EMAIL_DOMAINS = ("example.com", "example.org", "example.net", "kindi.invalid",
                         "users.noreply.github.com", "noreply.github.com", "codebuff.com",
                         "localhost")

PATTERNS = [
    ("private key", re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----")),
    ("AWS access key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("GitHub token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b")),
    ("OpenAI key", re.compile(r"\bsk-[A-Za-z0-9]{32,}\b")),
    ("Anthropic key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b")),
    ("Slack token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("Hugging Face token", re.compile(r"\bhf_[A-Za-z0-9]{30,}\b")),
    ("Stripe key", re.compile(r"\b(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,}\b")),
    ("npm token", re.compile(r"\bnpm_[A-Za-z0-9]{36}\b")),
    ("GitLab token", re.compile(r"\bglpat-[A-Za-z0-9_-]{20,}\b")),
    ("SendGrid key", re.compile(r"\bSG\.[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,}\b")),
    ("JWT", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
    # An incoming webhook URL is a bearer credential in the path: anyone holding it can post.
    ("Discord webhook", re.compile(r"discord(?:app)?\.com/api/webhooks/\d+/[A-Za-z0-9_-]+")),
    ("Slack webhook", re.compile(r"hooks\.slack\.com/services/[A-Za-z0-9/]+")),
    # A password embedded in a URL (scheme, user, secret, host) and an Authorization header are both
    # credentials that a provider-prefix rule cannot see.
    ("credential URL", re.compile(r"\b[a-z][a-z0-9+.-]*://[^\s:/@]{1,}:\S{2,}@")),
    ("bearer token", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/-]{20,}=*")),
    # A private address names a host on a LAN, which is where a personal network's devices live.
    ("private network address",
     re.compile(r"\b(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b")),
    # /home/kindi is the fixed non-root container user the Dockerfiles create, not a person's home directory
    ("local home path", re.compile(r"(?i)(?:[A-Z]:[\\/]Users[\\/][^\\/\s\"'<>]+|/home/(?![\[(]|kindi\b)[^/\s\"'<>]+)")),
    # A backslash-form drive path is machine-local data (a pack dir, a model cache): the docs write
    # repository paths as T:/kindi, so this shape is the machine-specific one. The 2026-11-16 audit
    # found exactly that shape (a drive letter, then a backslash-separated pack directory) in
    # tracked benchmark JSONs.
    ("local drive path", re.compile(r"(?i)\b[A-Z]:\\+(?:[A-Za-z0-9_.$~-]+\\+)+")),
    # A synced folder is a person's account and working tree even when the contents are mundane:
    # the account name and the sibling folder names are personal data.
    ("cloud storage path", re.compile(r"(?i)\b(?:dropbox|onedrive|google\s*drive|icloud\s*drive|nextcloud|owncloud|seafile)[\\/]+[^\s\"'<>|)]+")),
    ("email address", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
]

# The default Windows system roots are installed on every Windows host: a recorded driver
# registration path is evidence, not this machine's layout. A user home directory is still caught
# by the separate "local home path" rule, which is deliberately not allowlisted here.
SYSTEM_ROOT = re.compile(r"(?i)^[A-Z]:[\\/]+(?:windows|program files(?: \(x86\))?)[\\/]")

# Forward-slash drive roots (a drive letter, then `/` and at least one directory) are the same
# machine-local layout as the backslash form above, which the 2026-11-18 audit found was missed.
# The directory characters include a space and parentheses: an installer directory whose name has
# a space is the same layout as a home directory, and the 2026-11-25 audit found the narrow class
# skipped it (three benchmark scripts carried one).
# A root under a Windows system directory is allow-listed by `forward_roots` (SYSTEM_ROOT) on the
# same reasoning as the backslash rule: an install path is evidence, a home directory is personal.
# The rule is separate from
# PATTERNS on purpose: PATTERNS also drives the history gate, whose reviewed baseline predates
# these paths and must not grow for a current-tree cleanup. The repository's own checkout
# (`T:/kindi/`) stays allowed; a neighbouring directory whose name merely starts with the same
# letters does not.
FORWARD_DRIVE_ROOT = re.compile(r"(?i)\b[A-Z]:/+[A-Za-z0-9_.$~ ()+-]+/")
REPO_DRIVE_ROOT = re.compile(r"(?i)^t:/kindi/")


def forward_roots(line):
    """Forward-slash drive roots outside the repository's own `T:/kindi/` (a tuple)."""
    roots = (match.group(0) for match in FORWARD_DRIVE_ROOT.finditer(line))
    return tuple(root for root in roots if not REPO_DRIVE_ROOT.match(root)
                 and not SYSTEM_ROOT.match(root))


# Assignments with a long literal value, excluding the common placeholders and hashes.
GENERIC = re.compile(r"(?i)\b(api[_-]?key|secret|token|password|passwd)\b\s*[:=]\s*['\"]?([A-Za-z0-9_\-]{20,})")
HEX = re.compile(r"^[0-9a-fA-F]{32,}$")


def allowed_email(value):
    """True for a placeholder or a no-reply forge address (never a person's mailbox)."""
    domain = value.rsplit("@", 1)[-1].lower().strip(".")
    return any(domain == d or domain.endswith("." + d) for d in ALLOWED_EMAIL_DOMAINS)


def hits_in_line(line):
    """Detector names for one line of text, as a tuple (empty for a clean line)."""
    found = []
    for name, pattern in PATTERNS:
        match = pattern.search(line)
        if not match or ALLOW.search(match.group(0)):
            continue
        if name == "email address" and allowed_email(match.group(0)):
            continue
        if name == "local drive path" and SYSTEM_ROOT.match(match.group(0)):
            continue
        found.append(name)
    match = GENERIC.search(line)
    if match and not ALLOW.search(match.group(0)) and not HEX.match(match.group(2)):
        found.append("secret assignment")
    return tuple(found)
