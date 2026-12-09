"""Category definitions, portfolio-demo data dictionary, and cautious routing map.

IMPORTANT NOTICE:
All category labels and demo queue names in this module are portfolio-demo labels
designed to illustrate triage organization. They do NOT represent official DIAV
(Directorate of Indian Army Veterans) or government classification rules, and this
prototype does not determine eligibility, entitlement, or grievance outcomes.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List


NEEDS_REVIEW_CATEGORY = "Other or needs review"
NEEDS_REVIEW_QUEUE = "Needs Human Review"


@dataclass(frozen=True)
class CategorySpec:
    name: str
    demo_queue: str
    description: str
    belongs: List[str]
    does_not_belong: List[str]
    example_phrases: List[str]


CATEGORY_SPECS: List[CategorySpec] = [
    CategorySpec(
        name="Pension or payment query",
        demo_queue="Pension Review",
        description=(
            "Queries regarding a living veteran's service pension, disability pension "
            "element, arrears, PPO discrepancies, or monthly bank/portal disbursement."
        ),
        belongs=[
            "Delayed or missing monthly service pension credit",
            "PPO (Pension Payment Order) revision, OROP arrears, or commutation mismatch",
            "Bank CPPC or pension portal (e.g., SPARSH) payment hold or life-certificate sync issue",
            "Disability element calculation or stoppage in monthly pension",
        ],
        does_not_belong=[
            "Family pension or next-of-kin pension transfer after a veteran's death",
            "Non-pension welfare grants or daughter marriage/education scholarships",
            "Follow-up purely complaining about an existing ticket number without pension context",
        ],
        example_phrases=[
            "Monthly service pension has not been credited for two months after PPO update.",
            "OROP revision arrears are missing from my recent bank statement.",
            "Annual life certificate was submitted but pension payment is still on hold.",
        ],
    ),
    CategorySpec(
        name="Family pension or next-of-kin query",
        demo_queue="Pension Review",
        description=(
            "Queries from a spouse, dependent, or next-of-kin (NOK) regarding family "
            "pension sanction, transfer, delay, or dependent endorsement."
        ),
        belongs=[
            "Delayed or stopped family pension payment to spouse or dependent",
            "Initiating family pension transfer after a veteran's demise",
            "Missing or misspelled spouse/NOK endorsement in pension order for family pension",
            "Ordinary vs. special/liberalized family pension rate discrepancy",
        ],
        does_not_belong=[
            "Living veteran's own service pension delay or OROP calculation",
            "General service record corrections unrelated to family pension or NOK benefits",
            "One-time financial hardship grants from welfare funds",
        ],
        example_phrases=[
            "My family pension payment has not arrived for the last two months.",
            "Applying for NOK family pension transfer after my husband passed away.",
            "Spouse name needs endorsement on PPO so family pension can start.",
        ],
    ),
    CategorySpec(
        name="Healthcare or ECHS query",
        demo_queue="Healthcare Support",
        description=(
            "Queries involving veteran/dependent medical care, polyclinics, empanelled "
            "hospitals, referrals, medical reimbursements, or ECHS smart cards."
        ),
        belongs=[
            "ECHS smart card issuance, renewal, activation, or dependent card block",
            "Referral delays or cashless admission refusals at empanelled hospitals",
            "Pending medical bill reimbursement for emergency treatment",
            "Polyclinic medicine stockouts or specialist appointment bottlenecks",
        ],
        does_not_belong=[
            "Disability percentage assessment purely for pension arrears",
            "Financial grants for non-medical household emergencies",
            "Discharge book date corrections unrelated to medical eligibility",
        ],
        example_phrases=[
            "Empanelled hospital refused cashless treatment despite valid ECHS referral.",
            "Medical reimbursement claim submitted six months ago is still pending.",
            "Unable to renew dependent ECHS card due to portal verification error.",
        ],
    ),
    CategorySpec(
        name="Records or documentation",
        demo_queue="Records Review",
        description=(
            "Requests for service certificates, discharge book corrections, identity cards, "
            "verification of service particulars, or lost document duplicates."
        ),
        belongs=[
            "Spelling, date-of-birth, or service number correction in discharge book",
            "Duplicate ESM (Ex-Servicemen) identity card or ZSB registration certificate",
            "Verification of qualifying service records or character certificate request",
            "Missing Part II order entry or attestation record discrepancy",
        ],
        does_not_belong=[
            "Missing monthly pension payments once records are already verified",
            "ECHS polyclinic smart card medical treatment issues",
            "Job placement or skill training certificates",
        ],
        example_phrases=[
            "Need duplicate discharge book after original documents were lost in flooding.",
            "Date of birth in ESM identity card does not match my service records.",
            "Requesting Part II order copy for dependent name entry in record office.",
        ],
    ),
    CategorySpec(
        name="Welfare or financial assistance",
        demo_queue="Welfare Assistance Desk",
        description=(
            "Requests regarding benevolent grants, education scholarships, daughter marriage "
            "assistance, penury grants, mobility equipment, or distress relief."
        ),
        belongs=[
            "Children's education scholarship or hostel grant application",
            "Daughter marriage assistance or widow financial relief grant",
            "Penury / poverty / disaster distress financial assistance from welfare boards",
            "Mobility aid (wheelchair, hearing aid) welfare grant request",
        ],
        does_not_belong=[
            "Regular monthly service pension or family pension entitlement",
            "Hospitalization reimbursement under ECHS",
            "Employment placement or vocational reskilling courses",
        ],
        example_phrases=[
            "Applied for daughter marriage welfare grant four months ago with no update.",
            "Seeking children education scholarship status under veteran welfare fund.",
            "Elderly non-pensioner widow requesting penury financial assistance.",
        ],
    ),
    CategorySpec(
        name="Employment, resettlement, or training",
        demo_queue="Transition Support",
        description=(
            "Queries about second-career placement, skill certification, resettlement "
            "courses, security agency empanelment, or ESM job reservation."
        ),
        belongs=[
            "DGR / resettlement vocational training course enrollment or certificate",
            "ESM quota verification for civilian government or PSU job recruitment",
            "Security agency sponsorship, job fair registration, or entrepreneurship loan referral",
            "Skill equivalency certificate from military trade to civilian qualification",
        ],
        does_not_belong=[
            "Service record corrections not tied to employment verification",
            "Welfare grants for household distress or scholarships",
            "Pension payment or medical card queries",
        ],
        example_phrases=[
            "Need trade equivalency certificate for civilian technical job application.",
            "Registered for resettlement computer course but batch allocation is pending.",
            "Clarification on ESM age relaxation and quota certificate for bank exam.",
        ],
    ),
    CategorySpec(
        name="Grievance about an existing service request",
        demo_queue="Case Follow-Up Queue",
        description=(
            "Meta-complaints about stalled, prematurely closed, or unanswered prior "
            "grievance tickets where the primary issue is ticket handling or escalation."
        ),
        belongs=[
            "Previous grievance ticket marked resolved without any actual action or reply",
            "Repeated reminders on an older tracking ID with zero status movement",
            "Request to reopen a wrongly closed case or escalate a delayed helpline ticket",
            "Complaint about contradictory replies or lost attachments on an open reference",
        ],
        does_not_belong=[
            "First-time submission about pension, ECHS, records, welfare, or jobs",
            "Clear domain complaints that do not center on an existing ticket's handling",
        ],
        example_phrases=[
            "My earlier ticket was closed as resolved without anyone contacting me.",
            "Sent three reminders on my previous complaint reference with no response.",
            "Requesting escalation because my open case has been stuck for 90 days.",
        ],
    ),
    CategorySpec(
        name=NEEDS_REVIEW_CATEGORY,
        demo_queue=NEEDS_REVIEW_QUEUE,
        description=(
            "Fallback bucket for vague, multi-department, non-veteran-service, or "
            "unintelligible inputs that should not be auto-routed to a specialist queue."
        ),
        belongs=[
            "Extremely short or ambiguous messages lacking context (e.g., 'please help urgent')",
            "Queries outside veteran services (e.g., municipal tax, civilian train ticket)",
            "Mixed multi-issue narratives spanning 3+ unrelated queues equally",
            "Garbled text or unclear attachments with no identifiable request",
        ],
        does_not_belong=[
            "Any grievance with a clear primary domain among the seven specific categories",
        ],
        example_phrases=[
            "Please call me back urgently regarding my matter.",
            "Need help with municipal property tax bill and local electricity meter.",
            "Not sure where to apply, everything is pending and I lost all papers and pay.",
        ],
    ),
]

CATEGORY_NAMES: List[str] = [spec.name for spec in CATEGORY_SPECS]
CATEGORY_TO_QUEUE: Dict[str, str] = {spec.name: spec.demo_queue for spec in CATEGORY_SPECS}
SPEC_BY_NAME: Dict[str, CategorySpec] = {spec.name: spec for spec in CATEGORY_SPECS}


def export_category_dictionary(output_path: str | Path) -> Path:
    """Write the category data dictionary to JSON for documentation and UI display."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "notice": (
            "Portfolio-demo category definitions and demo queue mappings only. "
            "Not official DIAV or government classification rules."
        ),
        "categories": [asdict(spec) for spec in CATEGORY_SPECS],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path
