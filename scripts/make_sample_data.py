"""Generate a small, fully synthetic multimodal corpus (fictional company, fictional people).

data/samples/
  q3_security_report.pdf   4 pages: findings, vendor issues, incident, remediation owners
  q2_security_report.pdf   3 pages: previous quarter (hard negatives: same vocabulary, other IDs)
  vendor_risk_policy.pdf   3 pages: tiers, SLAs, review cadence
  security_handbook.pdf    2 pages: employee rules (distractor content)
  network_diagram.png      architecture diagram (text inside the image only)
  phishing_chart.png       bar chart
  budget_pie.png           pie chart
  townhall.mp4             5 slides + synthetic narration (macOS `say`), ~80 s
  townhall_timeline.json   slide start/end seconds (used to label eval questions)

Some facts exist ONLY in the narration (spoken) or ONLY inside images, so each modality is
genuinely needed.  Usage:  python -m scripts.make_sample_data
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pymupdf as fitz
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent.parent / "data" / "samples"

FONT_PATHS = ["/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf",
              "/System/Library/Fonts/Helvetica.ttc",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
BOLD_PATHS = ["/System/Library/Fonts/Supplemental/Arial Bold.ttf"] + FONT_PATHS


def font(size: int, bold: bool = False):
    for p in (BOLD_PATHS if bold else FONT_PATHS):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


# ============================================================================ PDFs
REPORT = [
    """Halcyon Trust Services - Q3 2026 Security Review

1. Executive summary

The Q3 2026 Security Review was presented by Asha Rao, Chief Information Security Officer of Halcyon Trust Services, to the Technology Risk Committee on 14 October 2026.

Overall security posture improved during the quarter. The mean time to detect (MTTD) security events fell to 3 hours, down from 9 hours in Q2 2026, after the Security Operations Center moved to 24x7 coverage. Patch compliance for internal servers reached 96 percent.

Two third-party (vendor) issues and one significant incident are reported in this review. The most serious issue is an unpatched remote-access gateway supplied by a vendor, described in section 2.

2. Scope and method

The review covers all production systems, the custody platform, corporate IT and the 14 vendors classified as Tier 1 under the Vendor Risk Policy. Evidence was collected from vulnerability scans, SOC alerts, vendor attestations and interviews with system owners.""",

    """3. Third-party (vendor) findings

Finding V-1 (critical). Kestrel Networks supplies the remote-access VPN gateway (model KX-9 Edge) used by all remote staff. The gateway firmware is affected by advisory KSA-2026-0417, a critical authentication bypass. The vendor patch has been outstanding for 41 days, which breaches the 14-day remediation requirement for Tier 1 vendors. Asha Rao flagged Kestrel Networks as a high-risk vendor. The finding is tracked in ticket SEC-4127.

Finding V-2 (medium). Orbis Cloud provides the offsite backup service for the custody platform. Six of nine Orbis Cloud administrator accounts did not have multi-factor authentication enabled. The vendor committed to enforce MFA by 15 November 2026. The finding is tracked in ticket SEC-4133.

Other vendors. Lumen Payroll and Atlas Print Services completed their annual assessments with no findings.""",

    """4. Incident summary

Incident INC-2291 (phishing). On 2 September 2026 a phishing campaign impersonating a custody client targeted the operations team. 37 mailboxes received a credential-harvesting email and 4 users entered their passwords on a look-alike domain, halcyon-trusts.com. The Security Operations Center, led by Daniel Okafor, contained the incident within 4 hours by resetting credentials and blocking the domain. No client data was exfiltrated.

Incident INC-2304 (lost device). A fully encrypted laptop was lost on 19 September 2026. It was remotely wiped; there was no data exposure.

Root cause analysis for INC-2291 showed that the affected users had not yet enrolled in phishing-resistant authentication.""",

    """5. Remediation plan and owners

Marco Lindqvist, Head of Infrastructure, is responsible for patching the Kestrel Networks VPN gateway (SEC-4127) by 30 November 2026. Until then, interim controls apply: geo-blocking of VPN logins outside approved countries and forced MFA re-enrollment.

Priya Natarajan, Chief Financial Officer, approved a budget of USD 1.2 million for the Zero Trust Access program in 2027. The program will replace the VPN gateway entirely.

Daniel Okafor leads the Security Operations Center and owns the rollout of FIDO2 hardware security keys to all 2,400 staff by the end of Q1 2027.

Elena Petrova, Head of Third-Party Risk, will re-assess Kestrel Networks and Orbis Cloud in December 2026.

The Q4 2026 Security Review is scheduled for 13 January 2027.""",
]

Q2_REPORT = [
    """Halcyon Trust Services - Q2 2026 Security Review

1. Executive summary

The Q2 2026 Security Review was presented by Asha Rao, Chief Information Security Officer, to the Technology Risk Committee on 15 July 2026.

The mean time to detect (MTTD) security events was 9 hours during the quarter. Patch compliance for internal servers was 91 percent. The Security Operations Center operated business-hours coverage only; a business case for 24x7 coverage was approved in June.

One vendor issue and one incident are reported in this review.""",

    """2. Third-party (vendor) findings

Finding V-7 (high). The quarterly restore test of the Orbis Cloud backup service failed: two of five sampled custody databases could not be restored within the 4-hour recovery time objective. The finding is tracked in ticket SEC-3981 and is owned by Marco Lindqvist, Head of Infrastructure.

Kestrel Networks, which supplies the remote-access VPN gateway, completed its quarterly assessment with no findings in Q2 2026. Its SOC 2 Type II report was received on 3 June 2026.

Lumen Payroll was reclassified from Tier 1 to Tier 2 because it no longer processes client data.""",

    """3. Incident summary

Incident INC-2107 (malware). On 22 May 2026 commodity malware was detected on a lobby visitor kiosk at the Dublin office. The kiosk was isolated within 30 minutes and rebuilt. The kiosk was not connected to the corporate network, so there was no lateral movement and no data exposure.

4. Plans for Q3 2026

Move the Security Operations Center to 24x7 coverage (owner: Daniel Okafor). Repeat the Orbis Cloud restore test in August. Begin planning a phishing-resistant authentication pilot.""",
]

POLICY = [
    """Halcyon Trust Services - Vendor Risk Policy (version 3.2)

Purpose. This policy defines how Halcyon Trust Services identifies, assesses and monitors risks from third parties (vendors and suppliers). The policy is owned by Elena Petrova, Head of Third-Party Risk, and approved by the Technology Risk Committee.

Vendor tiers. Every vendor is classified when it is onboarded:
Tier 1 (critical): the vendor can access client data or operates a system that the custody platform depends on.
Tier 2 (important): the vendor handles internal confidential data but not client data.
Tier 3 (low): no access to systems or non-public data.

The tier determines the depth and frequency of assessments.""",

    """Security requirements for vendors

Tier 1 vendors must remediate critical vulnerabilities within 14 calendar days of a patch being available, and high-severity vulnerabilities within 30 calendar days.

Multi-factor authentication is mandatory for all administrative and remote access to systems that process Halcyon data.

Tier 1 vendors must provide an independent SOC 2 Type II report every year and an annual penetration test summary.

Halcyon retains a contractual right to audit every Tier 1 and Tier 2 vendor.

Vendors must notify Halcyon of any security breach affecting Halcyon data within 24 hours of discovery.""",

    """Review cadence and exceptions

Tier 1 vendors are reviewed quarterly, Tier 2 vendors annually and Tier 3 vendors every two years.

Any exception to this policy requires written approval from the Chief Information Security Officer and expires after 90 days.

Data residency: client data must remain within approved regions (European Union and United States) unless the Technology Risk Committee approves otherwise.

Offboarding: when a contract ends, all vendor access must be revoked within one business day, and the vendor must provide a data deletion certificate within 30 days.""",
]

HANDBOOK = [
    """Halcyon Trust Services - Employee Security Handbook

Passwords and sign-in. Use passphrases of at least 14 characters, stored in the approved password manager, VaultKeeper. Never reuse a work password anywhere else. Multi-factor authentication is required for email, VPN and all internal applications.

Reporting phishing. If an email looks suspicious, do not click links or open attachments. Use the "Report Phish" button in Outlook, or call the Security Operations Center hotline on extension 4400. Reporting quickly matters more than being certain.

Clean desk. Lock confidential papers away at the end of the day and shred them when no longer needed.""",

    """Devices and travel

All laptops use full-disk encryption. Screens must lock automatically after 5 minutes of inactivity. Report a lost or stolen device to the IT Service Desk within 1 hour.

When travelling to high-risk countries, collect a loaner laptop from IT instead of taking your normal device.

Data classification. Information is classified as Public, Internal, Confidential or Restricted. Client data is always Restricted and may only be shared through approved channels.""",
]


def make_pdf(path: Path, pages: list[str]) -> None:
    doc = fitz.open()
    for text in pages:
        page = doc.new_page(width=595, height=842)       # A4
        rc = page.insert_textbox(fitz.Rect(56, 56, 539, 800), text, fontsize=10.5,
                                 fontname="helv", lineheight=1.35)
        assert rc >= 0, f"text overflow on a page of {path.name}"
    doc.save(path)


# ============================================================================ images
def network_diagram(path: Path) -> None:
    W, H = 1400, 800
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    d.text((W // 2, 40), "Remote access architecture (as of Q3 2026)", fill="black",
           font=font(36, True), anchor="mm")
    boxes = {
        "Remote staff\n(2,400 users)": (60, 330, 280, 470, "#dbeafe"),
        "Kestrel KX-9\nVPN Gateway": (380, 330, 620, 470, "#fee2e2"),
        "Firewall": (720, 330, 900, 470, "#e5e7eb"),
        "Core network": (1000, 330, 1200, 470, "#dcfce7"),
        "Custody Platform": (980, 600, 1220, 720, "#fef9c3"),
        "Orbis Cloud\nBackup": (980, 120, 1220, 240, "#ede9fe"),
    }
    for label, (x0, y0, x1, y1, col) in boxes.items():
        d.rounded_rectangle((x0, y0, x1, y1), 18, fill=col, outline="black", width=3)
        d.multiline_text(((x0 + x1) / 2, (y0 + y1) / 2), label, fill="black", font=font(26),
                         anchor="mm", align="center")

    def arrow(x0, y0, x1, y1):
        d.line((x0, y0, x1, y1), fill="black", width=4)
        import math
        a = math.atan2(y1 - y0, x1 - x0)
        for s in (2.6, -2.6):
            d.line((x1, y1, x1 - 18 * math.cos(a + s / 6), y1 - 18 * math.sin(a + s / 6)),
                   fill="black", width=4)
    arrow(280, 400, 378, 400)
    arrow(620, 400, 718, 400)
    arrow(900, 400, 998, 400)
    arrow(1100, 470, 1100, 598)
    arrow(1100, 330, 1100, 242)
    d.ellipse((560, 290, 620, 350), fill="#dc2626")
    d.text((590, 320), "!", fill="white", font=font(40, True), anchor="mm")
    d.text((500, 520), "KSA-2026-0417 unpatched\n(critical auth bypass)", fill="#b91c1c",
           font=font(26, True), anchor="mm", align="center")
    img.save(path)


def bar_chart(path: Path, size=(1280, 720)) -> Image.Image:
    W, H = size
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    d.text((W // 2, 50), "Phishing emails reported per quarter (2026)", fill="black",
           font=font(40, True), anchor="mm")
    data = [("Q1", 120), ("Q2", 185), ("Q3", 342)]
    x0, base, bw, gap, scale = 260, H - 120, 180, 140, 1.4
    d.line((200, base, W - 150, base), fill="black", width=3)
    d.line((200, base, 200, 120), fill="black", width=3)
    for i, (q, v) in enumerate(data):
        x = x0 + i * (bw + gap)
        d.rectangle((x, base - v * scale, x + bw, base), fill="#2563eb" if q != "Q3" else "#dc2626")
        d.text((x + bw / 2, base - v * scale - 30), str(v), fill="black", font=font(34, True),
               anchor="mm")
        d.text((x + bw / 2, base + 40), q, fill="black", font=font(34), anchor="mm")
    img.save(path)
    return img


def pie_chart(path: Path, size=(1280, 720)) -> Image.Image:
    W, H = size
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    d.text((W // 2, 50), "2027 security budget: USD 1.2M", fill="black", font=font(40, True),
           anchor="mm")
    parts = [("Zero Trust Access", 45, "#2563eb"), ("SOC tooling", 25, "#16a34a"),
             ("Security training", 15, "#f59e0b"), ("Vendor assessments", 15, "#9333ea")]
    box = (120, 130, 620, 630)
    start = -90.0
    for name, pct, col in parts:
        end = start + pct * 3.6
        d.pieslice(box, start, end, fill=col, outline="white", width=4)
        start = end
    for i, (name, pct, col) in enumerate(parts):
        y = 220 + i * 90
        d.rectangle((700, y, 750, y + 50), fill=col)
        d.text((775, y + 25), f"{name}  {pct}%", fill="black", font=font(36), anchor="lm")
    img.save(path)
    return img


def text_slide(title: str, bullets: list[str], size=(1280, 720)) -> Image.Image:
    W, H = size
    img = Image.new("RGB", (W, H), "#0f172a")
    d = ImageDraw.Draw(img)
    d.text((80, 110), title, fill="white", font=font(54, True))
    d.line((80, 190, W - 80, 190), fill="#38bdf8", width=4)
    for i, b in enumerate(bullets):
        d.text((100, 250 + i * 80), "•  " + b, fill="#e2e8f0", font=font(38))
    d.text((W - 80, H - 50), "Halcyon Trust Services", fill="#94a3b8", font=font(24), anchor="rm")
    return img


# ============================================================================ video
SLIDES = [
    ("title", lambda: text_slide("Q3 2026 Security Town Hall",
                                 ["Asha Rao, Chief Information Security Officer",
                                  "Vendor risk  |  Phishing  |  2027 budget"]),
     "Welcome to the third quarter security town hall. I'm Asha Rao, chief information "
     "security officer. Today I will cover our vendor risks, the phishing campaign, and next "
     "year's budget."),
    ("vendor", lambda: text_slide("Vendor risk: Kestrel Networks",
                                  ["KX-9 VPN gateway: critical auth bypass",
                                   "Patch overdue (Tier 1 SLA is 14 days)",
                                   "Owner: Infrastructure, due 30 Nov"]),
     "Our biggest vendor risk this quarter is Kestrel Networks. Their VPN gateway still has a "
     "critical authentication bypass, and the patch is more than a month overdue. Marco "
     "Lindqvist's infrastructure team will patch it by the end of November."),
    ("phishing", None,
     "Phishing reports nearly doubled in the third quarter, mostly from a single campaign that "
     "used a look-alike domain. Thank you to everyone who used the report phish button. Daniel "
     "Okafor's operations center contained the attack within four hours."),
    ("budget", None,
     "Priya Natarajan approved one point two million dollars for our zero trust program, which "
     "will replace the VPN entirely during twenty twenty seven."),
    ("next", lambda: text_slide("Next steps",
                                ["Ransomware tabletop exercise",
                                 "Hardware security keys for everyone",
                                 "Questions: security team"]),
     "Two things are coming up. We will run a ransomware tabletop exercise on the ninth of "
     "December, and every employee will receive a hardware security key by the end of March. "
     "Thank you, and please send your questions to the security team."),
]


def run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def duration(path: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                          "default=nw=1:nk=1", str(path)], capture_output=True, text=True,
                         check=True)
    return float(out.stdout.strip())


def make_video(path: Path, timeline_path: Path) -> None:
    if not shutil.which("ffmpeg") or not shutil.which("say"):
        print("skip video: needs ffmpeg and macOS `say`")
        return
    tmp = Path(tempfile.mkdtemp())
    segs, timeline, t = [], [], 0.0
    for i, (name, make, narration) in enumerate(SLIDES):
        slide = tmp / f"s{i}.png"
        if name == "phishing":
            bar_chart(slide)
        elif name == "budget":
            pie_chart(slide)
        else:
            make().save(slide)
        audio = tmp / f"s{i}.aiff"
        run(["say", "-v", "Samantha", "-r", "170", "-o", str(audio), narration])
        seg = tmp / f"s{i}.mp4"
        d = round(duration(audio) + 1.0, 2)        # narration + 1 s pause; both streams cut to d
        run(["ffmpeg", "-y", "-loop", "1", "-framerate", "10", "-t", str(d), "-i", str(slide),
             "-i", str(audio), "-af", "apad", "-t", str(d), "-c:v", "libx264", "-tune",
             "stillimage", "-pix_fmt", "yuv420p", "-r", "10", "-c:a", "aac", "-ar", "44100",
             "-ac", "1", str(seg)])
        timeline.append({"slide": name, "start": round(t, 2), "end": round(t + d, 2),
                         "narration": narration})
        t += d
        segs.append(seg)
    lst = tmp / "list.txt"
    lst.write_text("".join(f"file '{s}'\n" for s in segs))
    # re-encode on concat so audio and video timestamps stay aligned across segments
    run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-r", "10", "-c:a", "aac", "-ar", "44100", str(path)])
    timeline_path.write_text(json.dumps(timeline, indent=1))
    shutil.rmtree(tmp)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    make_pdf(OUT / "q3_security_report.pdf", REPORT)
    make_pdf(OUT / "q2_security_report.pdf", Q2_REPORT)
    make_pdf(OUT / "vendor_risk_policy.pdf", POLICY)
    make_pdf(OUT / "security_handbook.pdf", HANDBOOK)
    network_diagram(OUT / "network_diagram.png")
    bar_chart(OUT / "phishing_chart.png", size=(1200, 700))
    pie_chart(OUT / "budget_pie.png", size=(1200, 700))
    make_video(OUT / "townhall.mp4", OUT / "townhall_timeline.json")
    # Domain vocabulary for Whisper's initial prompt (names/terms it would otherwise mishear)
    (OUT / "glossary.txt").write_text(
        "Asha Rao, Marco Lindqvist, Daniel Okafor, Priya Natarajan, Kestrel Networks, "
        "Halcyon Trust Services, phishing, ransomware, zero trust, VPN, CISO\n")
    for p in sorted(OUT.iterdir()):
        print(f"{p.name:28s} {p.stat().st_size / 1024:8.1f} KB")


if __name__ == "__main__":
    sys.exit(main())
