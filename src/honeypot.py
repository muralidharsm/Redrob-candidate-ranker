"""
honeypot.py
===========
Detect the ~80 honeypot candidates with subtly *impossible* profiles. The spec
forces honeypots to relevance tier 0 and disqualifies any submission with >10%
honeypots in the top 100, so we gate them out entirely (score := 0).

We detect them structurally -- the arithmetic of the profile has to be possible
-- and we are deliberately PRECISE rather than greedy. We calibrated each
check's firing rate against the full pool and kept only checks that fire on a
tiny fraction, consistent with "~80 honeypots in 100k". A noisy check we
explicitly REJECTED: "skill used longer than the whole career" fires ~2.8% of
the time because a skill legitimately spans multiple jobs -- normal data, not an
impossibility.

Calibrated firing counts on the released 100k pool:
    expert/advanced skill with 0 months used ........ 21
    a single role longer than the whole career ...... 19  (+24mo slack)
    role duration disagrees with its own dates ....... 24  (>24mo gap)
    >=10 'expert' skills with 0 months total .......... 0
"""

from datetime import date

_ROLE_SLACK = 24      # months tolerance for overlapping/parallel roles
_DATE_SLACK = 24      # months tolerance between stated duration and dates


def _months_between(start, end):
    try:
        sy, sm = int(start[:4]), int(start[5:7])
    except Exception:
        return None
    if end:
        try:
            ey, em = int(end[:4]), int(end[5:7])
        except Exception:
            return None
    else:
        ey, em = date.today().year, date.today().month
    return (ey - sy) * 12 + (em - sm)


def honeypot_flags(cand):
    """Return human-readable impossibility flags (empty == clean)."""
    flags = []
    prof = cand.get("profile", {})
    yoe_m = float(prof.get("years_of_experience", 0) or 0) * 12.0
    skills = cand.get("skills", []) or []
    hist = cand.get("career_history", []) or []

    # 1. expert/advanced in a skill with 0 months of actual usage
    ez = sum(1 for s in skills
             if (s.get("proficiency") or "").lower() in ("expert", "advanced")
             and s.get("duration_months") == 0)
    if ez >= 1:
        flags.append(f"{ez} expert/advanced skill(s) claimed with 0 months used")

    # 1b. extreme breadth of unfounded expertise
    experts = [s for s in skills if (s.get("proficiency") or "").lower() == "expert"]
    if len(experts) >= 10 and sum((s.get("duration_months") or 0) for s in experts) == 0:
        flags.append(f"{len(experts)} 'expert' skills with 0 months total usage")

    # 2 + 3. role-level impossibilities
    for r in hist:
        dur = r.get("duration_months", 0) or 0
        if yoe_m > 0 and dur > yoe_m + _ROLE_SLACK:
            flags.append(f"role '{r.get('title')}' {dur}mo exceeds career {yoe_m:.0f}mo")
        calc = _months_between(r.get("start_date"), r.get("end_date"))
        if calc is not None and dur > 0 and abs(calc - dur) > _DATE_SLACK:
            flags.append(
                f"role '{r.get('title')}' states {dur}mo but dates imply {calc}mo")

    return flags


def is_honeypot(cand):
    """A profile is a honeypot if it carries any arithmetic impossibility flag."""
    return len(honeypot_flags(cand)) > 0
