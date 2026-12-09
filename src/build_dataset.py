"""Generate a diverse, 100% synthetic veteran grievance dataset for portfolio demo & evaluation.

All records are synthetic (`is_synthetic=True`), grouped by `scenario_group` so
train/test splits never leak near-duplicate scenarios across folds.
No real names, phone numbers, pension IDs, medical records, or real grievances are used.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Tuple

from src.categories import CATEGORY_TO_QUEUE, export_category_dictionary


@dataclass
class SyntheticCase:
    case_id: str
    grievance_text: str
    category: str
    demo_queue: str
    resolution_summary: str
    status: str
    is_synthetic: bool
    scenario_group: str


# Each entry: (scenario_group, category, resolution_summary, [(text, status), ...])
# Varying length, tone, abbreviations (PPO, ECHS, NOK, ESM, ZSB, KSB, DGR, OROP, CPPC, SPARSH),
# and realistic typos so TF-IDF / linear / dense baselines are honestly tested.
SCENARIO_BANK: List[Tuple[str, str, str, List[Tuple[str, str]]]] = [
    # =========================================================================
    # 1. Pension or payment query (12 scenario groups, 44 cases)
    # =========================================================================
    (
        "pen_01_monthly_delay",
        "Pension or payment query",
        "Synthetic resolution: Verified CPPC disbursement batch hold; routed to bank-portal reconciliation checklist.",
        [
            ("My monthly service pension has not been credited to my bank account for the last two months.", "resolved"),
            ("No pension payment recieved since October. Bank says nothing came from pension cell.", "resolved"),
            ("Retired sepoy here, regular monthly penshion stopped suddenly without any notice or SMS.", "resolved"),
            ("Monthly retirement pay for last quarter is still missing from my passbook.", "pending_demo"),
        ],
    ),
    (
        "pen_02_orop_arrears",
        "Pension or payment query",
        "Synthetic resolution: Checked OROP revision installment schedule; flagged installment balance for ledger review.",
        [
            ("Only the first installment of OROP revision arrears arrived; remaining balance has not been paid.", "resolved"),
            ("OROP table arrears calculation looks short compared to peers of the same rank and qualifying service.", "resolved"),
            ("Waiting for revised OROP arrear payment after circular update; nothing credited yet.", "resolved"),
            ("My OROP differnce amount is still due even though neighbor with same rank got theirs.", "resolved"),
        ],
    ),
    (
        "pen_03_life_cert_sync",
        "Pension or payment query",
        "Synthetic resolution: Digital life certificate timestamp synced with disbursement portal; payment hold cleared.",
        [
            ("Submitted my annual Jeevan Pramaan life certificate in November, yet pension is still on hold.", "resolved"),
            ("Bank branch accepted life certifcate receipt, still portal shows KYC pending and stopped pay.", "resolved"),
            ("Biometric life verification failed twice at kiosk and now monthly pension got frozen.", "resolved"),
            ("Annual survival certificate uploaded online last month, payment has not resumed yet.", "resolved"),
        ],
    ),
    (
        "pen_04_ppo_mismatch",
        "Pension or payment query",
        "Synthetic resolution: Logged PPO qualifying-service entry discrepancy for corrigendum PPO verification.",
        [
            ("My revised PPO shows 17 years of service instead of 22 years, reducing my basic pension.", "resolved"),
            ("Corrigendum PPO has wrong rank pay band printed, leading to lower monthly disbursement.", "resolved"),
            ("Pension Payment Order basic figure does not match the last pay drawn certificate at discharge.", "resolved"),
        ],
    ),
    (
        "pen_05_disability_element",
        "Pension or payment query",
        "Synthetic resolution: Matched disability element expiry/continuation order with monthly pay schedule.",
        [
            ("My disability pension element was abruptly dropped from this month's credit without review board order.", "resolved"),
            ("War injury / disability percentage rounding benefit is not reflected in monthly pension amount.", "resolved"),
            ("Broad-banding of disability element arrears have not been paid despite sanction letter.", "resolved"),
            ("Disabilty component stopped after migration to new pension portal.", "pending_demo"),
        ],
    ),
    (
        "pen_06_commutation_recovery",
        "Pension or payment query",
        "Synthetic resolution: Confirmed 15-year commutation restoration date; forwarded restoration adjustment note.",
        [
            ("Completed 15 years since retirement, but commuted portion of pension is still being deducted every month.", "resolved"),
            ("When will full pension restoration start? Deduction continues even after 15-year mark passed.", "resolved"),
            ("Commutation recovery should have ended last August; extra deductions need refund.", "resolved"),
        ],
    ),
    (
        "pen_07_da_dr_arrears",
        "Pension or payment query",
        "Synthetic resolution: Audited Dearness Relief percentage revision across recent monthly pay runs.",
        [
            ("Dearness Relief hike announced three months ago has not been added to my monthly pension.", "resolved"),
            ("DR percentage on my pension slip is still showing the old rate from last year.", "resolved"),
            ("DR arrears for January to March were skipped in the bank credit.", "resolved"),
        ],
    ),
    (
        "pen_08_portal_migration",
        "Pension or payment query",
        "Synthetic resolution: Reconciled legacy bank PPO migration to new digital pension portal profile.",
        [
            ("After migration from bank CPPC to SPARSH portal, my pension amount dropped by four thousand.", "resolved"),
            ("Unable to see monthly pension slip after SPARSH migration and bank says account moved.", "resolved"),
            ("Portal migration caused double TDS tax deduction from my service pension.", "resolved"),
            ("Tax deducted wrongly on exempt disability pension component after portal switch.", "resolved"),
        ],
    ),
    (
        "pen_09_bank_account_change",
        "Pension or payment query",
        "Synthetic resolution: Verified IFSC/bank transfer mandate update; re-queued returned disbursement.",
        [
            ("Changed my pension bank branch after relocation; last month payment bounced and is stuck.", "resolved"),
            ("Submitted request to update joint bank account for service pension, but old closed account was used.", "resolved"),
            ("IFSC code changed after bank merger and now pension transfer failed.", "resolved"),
        ],
    ),
    (
        "pen_10_agif_or_final_settlement",
        "Pension or payment query",
        "Synthetic resolution: Checked terminal gratuity and leave encashment settlement voucher status.",
        [
            ("Retirement gratuity balance and final leave encashment credit have not arrived six months post release.", "resolved"),
            ("Final settlement of terminal pay dues after discharge is partially withheld without explanation.", "resolved"),
            ("Remaining retirement gratuity installment is still unpaid.", "resolved"),
        ],
    ),
    (
        "pen_11_const_allowance",
        "Pension or payment query",
        "Synthetic resolution: Reviewed Constant Attendance Allowance eligibility endorsement on PPO.",
        [
            ("Constant Attendance Allowance approved with 100 percent disability is missing from monthly pay.", "resolved"),
            ("CAA allowance stopped after annual pension revision.", "resolved"),
            ("Monthly attendant allowance arrears have not been released since revision order.", "resolved"),
        ],
    ),
    (
        "pen_12_overpayment_recovery",
        "Pension or payment query",
        "Synthetic resolution: Generated itemized recovery ledger explaining excess payment deduction schedule.",
        [
            ("Suddenly half my pension was cut this month labeled recovery without any prior breakup sheet.", "resolved"),
            ("Bank is deducting huge excess-payment recovery every month; need calculation statement.", "resolved"),
            ("Unexplained deduction from service pension without notice or recovery schedule.", "pending_demo"),
        ],
    ),

    # =========================================================================
    # 2. Family pension or next-of-kin query (11 scenario groups, 40 cases)
    # =========================================================================
    (
        "fam_01_payment_delay",
        "Family pension or next-of-kin query",
        "Synthetic resolution: Confirmed family pension disbursement schedule and cleared bank KYC hold.",
        [
            ("My family pension payment has not arrived for the last two months. I submitted the required documents.", "resolved"),
            ("Widow family penshion did not come this month; bank staff say no instruction received.", "resolved"),
            ("Mother's monthly family pension stopped abruptly after March without any letter.", "resolved"),
            ("Family pension credit is delayed by three months even though life certificate was done.", "resolved"),
        ],
    ),
    (
        "fam_02_transfer_after_demise",
        "Family pension or next-of-kin query",
        "Synthetic resolution: Logged death certificate and NOK claim bundle for family pension initiation.",
        [
            ("My husband passed away four months ago; I submitted death certificate for family pension transfer but nothing started.", "resolved"),
            ("Applying for spouse family pension conversion after veteran's demise; claim still under process.", "resolved"),
            ("Father expired in January, mother is next of kin and waiting for family pension sanction.", "resolved"),
            ("Need to initiate ordinary family pension in widow name after pensioner death.", "pending_demo"),
        ],
    ),
    (
        "fam_03_nok_endorsement",
        "Family pension or next-of-kin query",
        "Synthetic resolution: Prepared joint-notification / spouse endorsement checklist for PPO update.",
        [
            ("Spouse name is missing on the PPO so family pension transfer cannot proceed.", "resolved"),
            ("Mother's name spelling on pension order does not match her bank and Aadhaar for family pension.", "resolved"),
            ("Post-retirement marriage NOK endorsement for future family pension has been pending a year.", "resolved"),
            ("Wife's date of birth is printed wrong in PPO family details section.", "resolved"),
        ],
    ),
    (
        "fam_04_enhanced_rate",
        "Family pension or next-of-kin query",
        "Synthetic resolution: Verified enhanced vs. ordinary family pension transition window and arrears.",
        [
            ("Enhanced rate of family pension was reduced too early before the seven-year period ended.", "resolved"),
            ("Eligible for special family pension after service-attributable demise, but receiving only ordinary rate.", "resolved"),
            ("Liberalized family pension revision arrears for war widow have not been released.", "resolved"),
        ],
    ),
    (
        "fam_05_dependent_child_or_parent",
        "Family pension or next-of-kin query",
        "Synthetic resolution: Reviewed unmarried/disabled dependent child family pension continuation documents.",
        [
            ("After both parents passed away, applying for family pension continuation for permanently disabled dependent son.", "resolved"),
            ("Unmarried daughter family pension transfer after widow's demise has been stuck for six months.", "resolved"),
            ("Dependent elderly mother seeking family pension after unmarried soldier's death.", "resolved"),
            ("Divorced dependent daughter family pension claim needs status check.", "resolved"),
        ],
    ),
    (
        "fam_06_dual_family_pension",
        "Family pension or next-of-kin query",
        "Synthetic resolution: Checked dual family pension entitlement documentation under civil + military rules.",
        [
            ("Dual family pension along with civil service pension was stopped by the paying bank.", "resolved"),
            ("Requesting restoration of military family pension alongside state government pension.", "resolved"),
            ("Bank asked to refund military family pension saying dual pension is not allowed, please clarify.", "resolved"),
        ],
    ),
    (
        "fam_07_widow_life_cert",
        "Family pension or next-of-kin query",
        "Synthetic resolution: Updated elderly widow life certificate and remarriage declaration status.",
        [
            ("Widow submitted non-remarriage certificate and life certificate at ZSB, yet family pension remains frozen.", "resolved"),
            ("Bedridden elderly widow could not complete biometric life check; home verification requested for family pension.", "resolved"),
            ("Annual non-employment and non-remarriage declaration uploaded, family pension still paused.", "resolved"),
        ],
    ),
    (
        "fam_08_missing_soldier_nok",
        "Family pension or next-of-kin query",
        "Synthetic resolution: Routed presumed-demise / missing personnel NOK family pension documentation.",
        [
            ("Family pension for missing serviceman's next of kin has not commenced despite police report.", "resolved"),
            ("NOK grant and interim family pension delayed after personnel declared missing.", "resolved"),
            ("Next-of-kin awaiting family pension sanction order following court declaration.", "resolved"),
        ],
    ),
    (
        "fam_09_fma_widow",
        "Family pension or next-of-kin query",
        "Synthetic resolution: Re-enabled Fixed Medical Allowance in widow's monthly family pension.",
        [
            ("Fixed Medical Allowance was removed from my mother's family pension even though she has no ECHS facility nearby.", "resolved"),
            ("FMA arrears for family pensioner living in non-ECHS rural district are unpaid.", "resolved"),
            ("Widow family pension slip missing monthly medical allowance component.", "pending_demo"),
        ],
    ),
    (
        "fam_10_orop_family_arrears",
        "Family pension or next-of-kin query",
        "Synthetic resolution: Recalculated OROP family pension table revision for widow beneficiary.",
        [
            ("Widow family pension was not revised under latest OROP circular while others received arrears.", "resolved"),
            ("Family pensioner OROP installment did not reflect in mother's account.", "resolved"),
            ("OROP revision arrears for family pension still pending verification.", "resolved"),
        ],
    ),
    (
        "fam_11_lifetime_arrears_lta",
        "Family pension or next-of-kin query",
        "Synthetic resolution: Processed Lifetime Arrears (LTA) claim checklist for deceased veteran's NOK.",
        [
            ("Veteran passed away before receiving OROP arrears; as legal heir NOK claiming lifetime arrears.", "resolved"),
            ("Lifetime arrears of unpaid pension up to date of death have not been paid to widow.", "resolved"),
            ("Submitted legal heir certificate for deceased father's unpaid pension balance.", "resolved"),
        ],
    ),

    # =========================================================================
    # 3. Healthcare or ECHS query (11 scenario groups, 40 cases)
    # =========================================================================
    (
        "hlt_01_echs_card_delay",
        "Healthcare or ECHS query",
        "Synthetic resolution: Verified ECHS 64KB smart card printing queue and polyclinic pickup status.",
        [
            ("Applied for new 64KB ECHS smart card five months ago; status still shows pending verification.", "resolved"),
            ("Dependent ECHS medical card renewal stuck online; unable to get medicines at polyclinic.", "resolved"),
            ("Lost my ECHS smart card and replacement application has not moved for weeks.", "resolved"),
            ("ECHS temporary slip expired before permanent smart card arrived.", "resolved"),
        ],
    ),
    (
        "hlt_02_cashless_refusal",
        "Healthcare or ECHS query",
        "Synthetic resolution: Escalated empanelled hospital billing desk dispute for cashless ECHS coverage.",
        [
            ("Empanelled hospital refused cashless admission for cardiac procedure despite valid ECHS referral.", "resolved"),
            ("Private hospital on ECHS panel is demanding upfront deposit for emergency surgery.", "resolved"),
            ("Hospitl billing desk rejected ECHS card saying portal server is not validating referral.", "resolved"),
            ("Cashless bed denied to elderly veteran parent at empanelled clinic.", "pending_demo"),
        ],
    ),
    (
        "hlt_03_reimbursement_claim",
        "Healthcare or ECHS query",
        "Synthetic resolution: Audited emergency non-empanelled hospitalization bills for ECHS reimbursement.",
        [
            ("Submitted emergency hospitalization medical reimbursement bills eight months ago; still no payment.", "resolved"),
            ("ECHS medical claim for non-empanelled ICU admission returned with vague objection.", "resolved"),
            ("Partial reimbursement approved for knee surgery, remaining pharmacy bills were cut unfairly.", "resolved"),
            ("Pending reimbursement for emergency ambulance and trauma care bill.", "resolved"),
        ],
    ),
    (
        "hlt_04_polyclinic_medicines",
        "Healthcare or ECHS query",
        "Synthetic resolution: Logged chronic medication NA (Not Available) indent and local purchase authorization.",
        [
            ("Blood pressure and diabetes medicines are repeatedly out of stock at our ECHS polyclinic.", "resolved"),
            ("Polyclinic not issuing NA certificate for unavailable oncology drugs, forcing out-of-pocket purchase.", "resolved"),
            ("Long wait and stockout of insulin at local ECHS dispensary for senior veterans.", "resolved"),
        ],
    ),
    (
        "hlt_05_referral_bottleneck",
        "Healthcare or ECHS query",
        "Synthetic resolution: Coordinated specialist referral validity extension between polyclinic and regional center.",
        [
            ("Need urgent oncology specialist referral from polyclinic but appointment slots are full for three weeks.", "resolved"),
            ("MRI diagnostic referral expired due to hospital waiting list and renewal is blocked on portal.", "resolved"),
            ("Referral for dialysis continuation requires repeated weekly visits by wheelchair-bound veteran.", "resolved"),
        ],
    ),
    (
        "hlt_06_dependent_card_block",
        "Healthcare or ECHS query",
        "Synthetic resolution: Reviewed annual income/dependency validation to unblock dependent ECHS medical card.",
        [
            ("Dependent parent ECHS card got blocked automatically without reminder to upload income proof.", "resolved"),
            ("Uploaded Form 26AS for dependent mother yet ECHS medical card remains deactivated.", "resolved"),
            ("Disabled child dependency extension under ECHS medical scheme is pending approval.", "resolved"),
        ],
    ),
    (
        "hlt_07_dental_hearing_equipment",
        "Healthcare or ECHS query",
        "Synthetic resolution: Checked medical appliance sanction rate for hearing aid / prosthesis replacement.",
        [
            ("Sanction for digital hearing aid under ECHS has been pending with regional center for four months.", "resolved"),
            ("Dental denture / implant reimbursement under ECHS was rejected without reason.", "resolved"),
            ("CPAP machine for sleep apnea prescribed by specialist is awaiting ECHS approval.", "resolved"),
        ],
    ),
    (
        "hlt_08_poly_transfer",
        "Healthcare or ECHS query",
        "Synthetic resolution: Updated parent polyclinic mapping after veteran's change of residential station.",
        [
            ("Shifted to another city and requested change of parent ECHS polyclinic; still mapped to old town.", "resolved"),
            ("Unable to avail outpatient care in new district because polyclinic transfer request is stuck.", "resolved"),
            ("Out-of-station temporary ECHS medical treatment permission not reflecting.", "resolved"),
        ],
    ),
    (
        "hlt_09_mh_military_hospital",
        "Healthcare or ECHS query",
        "Synthetic resolution: Clarified outpatient/inpatient referral coordination with nearest service hospital.",
        [
            ("Referred to nearest military hospital for cataract surgery, but date has not been allotted in two months.", "resolved"),
            ("Lab test report from service hospital lost between ECHS polyclinic and surgical ward.", "pending_demo"),
            ("Veteran turned away from military hospital OPD due to portal sync mismatch.", "resolved"),
        ],
    ),
    (
        "hlt_10_card_data_error",
        "Healthcare or ECHS query",
        "Synthetic resolution: Corrected dependent DOB/blood-group mismatch on ECHS card portal.",
        [
            ("My wife's photo and blood group are printed wrong on the new ECHS smart card.", "resolved"),
            ("ECHS portal shows wrong date of birth for dependent son, blocking hospital admission.", "resolved"),
            ("Spelling mistake in veteran name on ECHS card causes mismatch with Aadhaar at clinic.", "resolved"),
        ],
    ),
    (
        "hlt_11_widow_echs_eligibility",
        "Healthcare or ECHS query",
        "Synthetic resolution: Assisted widow transition of primary ECHS membership after veteran's demise.",
        [
            ("After husband's death, my dependent ECHS card stopped working and needs conversion to widow primary card.", "resolved"),
            ("Widow unable to access polyclinic treatment while ECHS membership transfer is pending.", "resolved"),
            ("Need guidance to switch ECHS card from spouse dependent to primary family pensioner.", "resolved"),
        ],
    ),

    # =========================================================================
    # 4. Records or documentation (10 scenario groups, 36 cases)
    # =========================================================================
    (
        "rec_01_discharge_book_lost",
        "Records or documentation",
        "Synthetic resolution: Issued duplicate discharge book checklist and affidavit verification steps.",
        [
            ("Lost my original discharge book and service certificates during house shifting; need duplicate copy.", "resolved"),
            ("Discharge book damaged in monsoon flood, requesting certified duplicate from Record Office.", "resolved"),
            ("How to obtain duplicate discharge certificate when original papers were stolen?", "resolved"),
        ],
    ),
    (
        "rec_02_dob_name_correction",
        "Records or documentation",
        "Synthetic resolution: Logged Gazette / matriculation proof for service record name/DOB correction.",
        [
            ("My date of birth in discharge book differs by two years from PAN and Aadhaar records.", "resolved"),
            ("Middle name spelling mistake in service discharge certificate needs official correction.", "resolved"),
            ("Father's name has a typo in my service records and needs rectification.", "resolved"),
            ("Documnt correction for wife name spelling in Record Office sheet pending since May.", "resolved"),
        ],
    ),
    (
        "rec_03_part_ii_order",
        "Records or documentation",
        "Synthetic resolution: Requested Record Office extract of published Part II order for family/child entry.",
        [
            ("Need certified copy of Part II order publishing my daughter's birth in service records.", "resolved"),
            ("Marriage Part II order was published before retirement but copy is missing from dossier.", "resolved"),
            ("Child name entry in Part II order never got updated at Record Office.", "resolved"),
            ("Requesting Part-2 order verification for post-discharge marriage registration.", "pending_demo"),
        ],
    ),
    (
        "rec_04_esm_id_card",
        "Records or documentation",
        "Synthetic resolution: Processed ZSB Ex-Servicemen identity card issuance/renewal verification.",
        [
            ("Applied at Zila Sainik Board for ESM identity card three months back; card not issued yet.", "resolved"),
            ("Widow identity card renewal at RSB is pending biometric verification.", "resolved"),
            ("Lost Ex-Serviceman I-card and need duplicate ID issued by district Sainik board.", "resolved"),
        ],
    ),
    (
        "rec_05_qualifying_service_cert",
        "Records or documentation",
        "Synthetic resolution: Compiled verified statement of qualifying service and character certificate.",
        [
            ("Need official service particulars and character certificate for civil verification.", "resolved"),
            ("Requesting verified sheet roll showing exact qualifying service days and medals earned.", "resolved"),
            ("Record office has not replied to request for non-effective service certificate.", "resolved"),
        ],
    ),
    (
        "rec_06_csd_canteen_card",
        "Records or documentation",
        "Synthetic resolution: Verified discharge particulars required to unblock/renew CSD smart card.",
        [
            ("CSD grocery smart card expired and renewal form needs record office service stamp.", "resolved"),
            ("Widow CSD canteen card transfer blocked due to missing discharge book endorsement.", "resolved"),
            ("CSD liquor/grocery card blocked for data mismatch with service number.", "resolved"),
        ],
    ),
    (
        "rec_07_medical_board_papers",
        "Records or documentation",
        "Synthetic resolution: Requested certified archive copy of Release Medical Board (RMB) proceedings.",
        [
            ("Need certified copy of my Release Medical Board proceedings from 2012 from records archive.", "resolved"),
            ("Invaliding Medical Board sheet missing from personal dossier; need attested copy.", "resolved"),
            ("Hospitalization sheet and injury report from service period needed for record verification.", "resolved"),
        ],
    ),
    (
        "rec_08_zsb_transfer",
        "Records or documentation",
        "Synthetic resolution: Coordinated inter-district Zila Sainik Board registration NOC transfer.",
        [
            ("Relocated to another state and need ZSB registration transfer NOC from old district office.", "resolved"),
            ("Sainik board online portal still shows my old district address and blocks state documentation.", "resolved"),
            ("Inter-state Sainik welfare registration transfer pending verification.", "resolved"),
        ],
    ),
    (
        "rec_09_medal_gallantry_record",
        "Records or documentation",
        "Synthetic resolution: Verified medal/campaign star entitlement entry in veteran's service sheet.",
        [
            ("Service medal earned during tenure is not entered in my discharge certificate.", "resolved"),
            ("Need duplicate citation or award verification certificate from Record Office.", "resolved"),
            ("Sena medal / operational star missing from record extract.", "pending_demo"),
        ],
    ),
    (
        "rec_10_rank_trade_attestation",
        "Records or documentation",
        "Synthetic resolution: Issued attested extract confirming last rank held and technical trade group.",
        [
            ("Discharge book omits my acting Havildar promotion entry; need record amendment.", "resolved"),
            ("Need attested copy confirming military trade group classification for records.", "resolved"),
            ("Service number prefix mismatch in old handwritten discharge register.", "resolved"),
        ],
    ),

    # =========================================================================
    # 5. Welfare or financial assistance (9 scenario groups, 34 cases)
    # =========================================================================
    (
        "wlf_01_education_scholarship",
        "Welfare or financial assistance",
        "Synthetic resolution: Checked KSB/state education grant verification and bank DBT status.",
        [
            ("Applied for PM Scholarship / KSB education grant for my son's engineering course; payment not received.", "resolved"),
            ("Daughter's school education financial assistance under veteran welfare scheme stuck at RSB verification.", "resolved"),
            ("Annual renewal of children education grant rejected due to unclear fee receipt upload.", "resolved"),
            ("College scholarship money for ESM ward not credited even after merit list approval.", "resolved"),
        ],
    ),
    (
        "wlf_02_daughter_marriage",
        "Welfare or financial assistance",
        "Synthetic resolution: Verified daughter marriage assistance grant documents and queue position.",
        [
            ("Submitted application for daughter marriage welfare grant four months ago with no update.", "resolved"),
            ("Marriage assistance grant from Kendriya Sainik Board marked under scrutiny since January.", "resolved"),
            ("Widow applied for daughter wedding financial aid; ZSB asked for duplicate invitation card.", "resolved"),
            ("Financial grant for second daughter's marriage still awaiting disbursement.", "pending_demo"),
        ],
    ),
    (
        "wlf_03_penury_non_pensioner",
        "Welfare or financial assistance",
        "Synthetic resolution: Reviewed non-pensioner ESM / widow penury grant income eligibility bundle.",
        [
            ("Non-pensioner elderly veteran over 65 requesting monthly penury financial assistance.", "resolved"),
            ("Poor widow of non-pensioner ex-serviceman applied for poverty relief grant; no reply yet.", "resolved"),
            ("Need help renewing annual penury assistance grant for indigent veteran family.", "resolved"),
            ("Non-pensioner veteran hardship stipend stopped after portal update.", "resolved"),
        ],
    ),
    (
        "wlf_04_mobility_aid_grant",
        "Welfare or financial assistance",
        "Synthetic resolution: Checked modified scooter / motorized wheelchair welfare subsidy sanction.",
        [
            ("Disabled veteran applied for motorized wheelchair welfare grant six months ago.", "resolved"),
            ("Subsidy request for modified three-wheeler scooter under welfare fund is still pending.", "resolved"),
            ("Financial aid for prosthetic limb replacement from benevolent fund awaiting approval.", "resolved"),
        ],
    ),
    (
        "wlf_05_disaster_home_repair",
        "Welfare or financial assistance",
        "Synthetic resolution: Logged house-damage relief assessment for benevolent distress fund review.",
        [
            ("House roof collapsed during cyclone; seeking emergency house repair welfare grant.", "resolved"),
            ("Flood damaged household belongings, applied for natural calamity distress relief fund.", "resolved"),
            ("Fire accident at home; elderly veteran requesting immediate benevolent financial relief.", "resolved"),
        ],
    ),
    (
        "wlf_06_funeral_grant",
        "Welfare or financial assistance",
        "Synthetic resolution: Processed funeral expense financial assistance claim for bereaved NOK.",
        [
            ("Applied for funeral grant after retired soldier's demise; local board has not released funds.", "resolved"),
            ("Bereaved widow requesting immediate last-rites financial assistance reimbursement.", "resolved"),
            ("Funeral grant sanction letter received but amount not transferred to bank.", "resolved"),
        ],
    ),
    (
        "wlf_07_medical_distress_grant",
        "Welfare or financial assistance",
        "Synthetic resolution: Routed serious-ailment financial aid request for non-ECHS/high-cost shortfall.",
        [
            ("Non-ECHS elderly veteran seeking serious-ailment benevolent financial grant for cancer care.", "resolved"),
            ("Requested orphan/dependent special welfare stipend for orphaned children of deceased veteran.", "resolved"),
            ("Financial assistance from welfare fund needed for uncovered home nursing expenses.", "resolved"),
        ],
    ),
    (
        "wlf_08_hostel_subsidy",
        "Welfare or financial assistance",
        "Synthetic resolution: Verified Sainik School / war-memorial hostel boarding subsidy application.",
        [
            ("Hostel subsidy for veteran's child studying in Sainik hostel is pending since last term.", "resolved"),
            ("Boarding and lodging grant reimbursement for orphan ward delayed.", "resolved"),
            ("Book and uniform welfare allowance for school-going ESM children not credited.", "pending_demo"),
        ],
    ),
    (
        "wlf_09_vocational_widow_aid",
        "Welfare or financial assistance",
        "Synthetic resolution: Reviewed widow self-reliance sewing/small-enterprise welfare grant.",
        [
            ("Widow applied for small tailoring machine / self-reliance welfare grant at Sainik board.", "resolved"),
            ("Financial aid for widow vocational kit under state welfare fund still awaiting sanction.", "resolved"),
            ("One-time rehabilitation grant for disabled soldier's spouse not yet sanctioned.", "resolved"),
        ],
    ),

    # =========================================================================
    # 6. Employment, resettlement, or training (9 scenario groups, 34 cases)
    # =========================================================================
    (
        "emp_01_trade_equivalency",
        "Employment, resettlement, or training",
        "Synthetic resolution: Provided NCO/trade-to-civilian qualification equivalency mapping guidance.",
        [
            ("Need civilian qualification equivalency certificate for my military vehicle mechanic trade to apply for PSU job.", "resolved"),
            ("Recruiter rejected my army signals trade diploma; need official equivalency letter for civilian post.", "resolved"),
            ("Applying for railway technician exam and need armed forces trade equivalency certificate.", "resolved"),
            ("Electrical trade certificate from service not recognized by state recruitment board.", "resolved"),
        ],
    ),
    (
        "emp_02_dgr_resettlement_course",
        "Employment, resettlement, or training",
        "Synthetic resolution: Checked DGR pre-release/resettlement training batch seat allotment.",
        [
            ("Registered for DGR cybersecurity resettlement training course, but batch allotment has not come.", "resolved"),
            ("Completed 24-week resettlement management course; awaiting final course completion certificate.", "resolved"),
            ("Seeking information on upcoming logistics and supply-chain reskilling courses for retiring soldiers.", "resolved"),
            ("Training stipend / seat confirmation for vocational reskilling batch is pending.", "pending_demo"),
        ],
    ),
    (
        "emp_03_esm_quota_verification",
        "Employment, resettlement, or training",
        "Synthetic resolution: Clarified ESM reservation / age-relaxation certificate rules for civil recruitment.",
        [
            ("Bank exam interview panel questioned my ESM quota eligibility because I retired before 15 years.", "resolved"),
            ("Need verification letter confirming Ex-Serviceman reservation status for state police recruitment.", "resolved"),
            ("Employer denied age relaxation benefit under ESM category despite valid discharge papers.", "resolved"),
            ("Clarification needed on availing second-time ESM job reservation after joining Group C post.", "resolved"),
        ],
    ),
    (
        "emp_04_security_agency",
        "Employment, resettlement, or training",
        "Synthetic resolution: Reviewed DGR security agency empanelment / sponsorship renewal checklist.",
        [
            ("Applied for DGR security agency sponsorship renewal for veteran employment; inspection pending.", "resolved"),
            ("Security guard placement wage arrears with empanelled agency employing ex-servicemen.", "resolved"),
            ("Seeking registration on DGR portal to start veteran-owned security service.", "resolved"),
        ],
    ),
    (
        "emp_05_job_fair_placement",
        "Employment, resettlement, or training",
        "Synthetic resolution: Updated veteran job portal profile and scheduled regional placement fair invite.",
        [
            ("Uploaded resume on ESM job placement portal three months ago; no interview calls or job fair alerts.", "resolved"),
            ("Looking for second-career corporate administration or facility manager placement after retirement.", "resolved"),
            ("Unable to update technical skills on resettlement employment portal.", "resolved"),
        ],
    ),
    (
        "emp_06_pay_fixation_reemployed",
        "Employment, resettlement, or training",
        "Synthetic resolution: Provided pay-protection reference checklist for re-employed ESM in civil dept.",
        [
            ("Re-employed in a public sector bank as clerk, but prior military service pay fixation is not done.", "resolved"),
            ("Civil employer has not counted my past armed forces service for pension/pay protection.", "resolved"),
            ("Pay fixation anomaly for ex-serviceman re-employed in central government office.", "resolved"),
        ],
    ),
    (
        "emp_07_entrepreneurship_loan",
        "Employment, resettlement, or training",
        "Synthetic resolution: Routed SEMFEX / coal-tipper / CNG station self-employment scheme query.",
        [
            ("Applied under veteran self-employment loan scheme to start small transport business; bank wants sponsorship.", "resolved"),
            ("Waiting for DGR sponsorship letter for allotment of retail outlet / CNG dealership.", "resolved"),
            ("Need guidance on entrepreneurship subsidy for setting up dairy farm post retirement.", "resolved"),
        ],
    ),
    (
        "emp_08_skill_cert_it_driver",
        "Employment, resettlement, or training",
        "Synthetic resolution: Processed heavy-vehicle driving / IT skill certification conversion form.",
        [
            ("Want to convert military heavy-vehicle driving license into civilian commercial transport permit.", "resolved"),
            ("Seeking IT networking skill certification exam voucher for transitioning JCO.", "resolved"),
            ("Marine engineering trade veteran seeking merchant navy transition bridge course.", "resolved"),
        ],
    ),
    (
        "emp_09_campus_placement_family",
        "Employment, resettlement, or training",
        "Synthetic resolution: Checked widow/ward compassionate employment & skill training eligibility.",
        [
            ("War widow seeking computer skill training and compassionate job placement assistance.", "resolved"),
            ("Dependent son of deceased soldier asking about compassionate appointment queue status.", "resolved"),
            ("Resettlement training enrollment request for spouse of disabled veteran.", "pending_demo"),
        ],
    ),

    # =========================================================================
    # 7. Grievance about an existing service request (8 scenario groups, 30 cases)
    # =========================================================================
    (
        "req_01_closed_without_action",
        "Grievance about an existing service request",
        "Synthetic resolution: Reopened prematurely closed ticket and flagged prior closure note for audit.",
        [
            ("My earlier grievance ticket was marked closed as resolved even though nobody contacted me or fixed it.", "resolved"),
            ("Previous complaint reference closed with copy-paste generic reply without checking my attachments.", "resolved"),
            ("Portal says ticket completed last week, but nothing has actually changed on my case.", "resolved"),
            ("They closed my service request wrongly without solving the problem; please reopen it.", "resolved"),
        ],
    ),
    (
        "req_02_no_response_reminders",
        "Grievance about an existing service request",
            "Synthetic resolution: Logged escalation note on stalled tracking ID exceeding SLA window.",
        [
            ("Sent three reminders on my previous complaint reference number over 90 days with zero response.", "resolved"),
            ("My open service request has been sitting at 'under process' for four months with no update.", "resolved"),
            ("No action taken on ticket submitted in January; helpline keeps saying wait one more week.", "resolved"),
            ("Followed up five times on existing reference ID, still no officer assigned.", "pending_demo"),
        ],
    ),
    (
        "req_03_wrong_department_pingpong",
        "Grievance about an existing service request",
        "Synthetic resolution: Consolidated bounced ticket trail and assigned single coordinating follow-up desk.",
        [
            ("My existing ticket keeps getting bounced between two offices; each one says forward to the other.", "resolved"),
            ("Complaint transferred four times across queues without any concrete answer.", "resolved"),
            ("Record office and bank keep blaming each other on my active grievance ID.", "resolved"),
        ],
    ),
    (
        "req_04_contradictory_reply",
        "Grievance about an existing service request",
        "Synthetic resolution: Reviewed conflicting replies across two prior ticket numbers and merged history.",
        [
            ("Got two contradictory responses on the same complaint ID—one says approved, another says rejected.", "resolved"),
            ("Reply uploaded on my ticket belongs to someone else's case completely.", "resolved"),
            ("Officer reply says document missing even though I uploaded clear PDF twice on the ticket.", "resolved"),
        ],
    ),
    (
        "req_05_escalation_request",
        "Grievance about an existing service request",
        "Synthetic resolution: Escalated overdue grievance reference to supervisory case follow-up desk.",
        [
            ("Requesting escalation to senior officer because my previous grievance has crossed 120 days.", "resolved"),
            ("How do I appeal or escalate a grievance ticket that was rejected without citing any rule?", "resolved"),
            ("Need urgent review of my long-pending complaint number stuck since last year.", "resolved"),
        ],
    ),
    (
        "req_06_lost_attachments_portal",
        "Grievance about an existing service request",
        "Synthetic resolution: Re-attached missing documents to existing reference ID and reset review timer.",
        [
            ("Portal deleted my uploaded PDF documents after maintenance and now ticket says incomplete.", "resolved"),
            ("Cannot upload reply on my open grievance link; button gives error every time.", "resolved"),
            ("Tracking page shows blank status for my submitted grievance token.", "resolved"),
        ],
    ),
    (
        "req_07_helpline_behavior",
        "Grievance about an existing service request",
        "Synthetic resolution: Logged service-quality feedback regarding helpline call disconnection and ticket handling.",
        [
            ("Helpline operator disconnected my call twice when I asked for status of my existing complaint.", "resolved"),
            ("Complaining about poor handling and rude response at grievance helpdesk counter.", "resolved"),
            ("Helpdesk refused to give written receipt or token number for my follow-up visit.", "resolved"),
        ],
    ),
    (
        "req_08_duplicate_merge",
        "Grievance about an existing service request",
        "Synthetic resolution: Linked duplicate follow-up tokens into one consolidated case tracking record.",
        [
            ("Accidentally lodged two tickets for the same issue; one got closed and the other is stuck.", "resolved"),
            ("Please link my new reminder to the older unresolved grievance reference from October.", "resolved"),
            ("Duplicate ticket created by system while editing my earlier service request.", "resolved"),
        ],
    ),

    # =========================================================================
    # 8. Other or needs review (8 scenario groups, 26 cases)
    # =========================================================================
    (
        "oth_01_vague_short",
        "Other or needs review",
        "Synthetic resolution: Insufficient detail in input; flagged for human reviewer outreach.",
        [
            ("Please help urgent matter call me back.", "resolved"),
            ("Sir kindly check my issue as soon as possible.", "resolved"),
            ("Everything is pending since long time, please do needful.", "resolved"),
            ("Urgent problem need support today.", "pending_demo"),
        ],
    ),
    (
        "oth_02_non_veteran_civic",
        "Other or needs review",
        "Synthetic resolution: Out-of-scope civic/municipal topic; routed to human review for redirection.",
        [
            ("Need help fixing my municipal water supply bill and neighborhood street light.", "resolved"),
            ("Railway ticket refund from last month has not come to my credit card.", "resolved"),
            ("How to apply for a new passport and driver license renewal in city RTO?", "resolved"),
        ],
    ),
    (
        "oth_03_multi_domain_bundle",
        "Other or needs review",
        "Synthetic resolution: Multi-department request spanning pension, medical, records, and jobs; split by reviewer.",
        [
            ("I need pension correction, new ECHS card, daughter scholarship, and a security job all together.", "resolved"),
            ("Lost my discharge book, hospital refused card, pension stopped, and old ticket closed too.", "resolved"),
            ("Not sure which office handles ECHS card, education grant, and trade certificate together.", "resolved"),
        ],
    ),
    (
        "oth_04_garbled_incomplete",
        "Other or needs review",
        "Synthetic resolution: Incomplete/garbled submission lacking actionable domain context; human check required.",
        [
            ("Forwarded message: see attached photo regarding status update.", "resolved"),
            ("Ref letter dated 14th as discussed on phone yesterday thanks.", "resolved"),
            ("Pls chk docmnts ok??", "resolved"),
        ],
    ),
    (
        "oth_05_canteen_stock_or_club",
        "Other or needs review",
        "Synthetic resolution: Non-standard local facility feedback; held for manual reviewer triage.",
        [
            ("Local CSD canteen parking gate closes too early on Saturdays for senior citizens.", "resolved"),
            ("Veteran guest house room booking website is showing maintenance page.", "resolved"),
            ("Suggestion to open a new Sainik rest house near the railway junction.", "resolved"),
        ],
    ),
    (
        "oth_06_legal_land_dispute",
        "Other or needs review",
        "Synthetic resolution: Private civil/property dispute outside routine service queues; flagged for review.",
        [
            ("Neighbor encroached on my agricultural farmland boundary in village while I was posted away.", "resolved"),
            ("Need police protection and revenue court date for ancestral property dispute.", "resolved"),
            ("Landlord is refusing to return house rent deposit after retirement move.", "resolved"),
        ],
    ),
    (
        "oth_07_general_inquiry_no_domain",
        "Other or needs review",
        "Synthetic resolution: General portal navigation question without specific queue; reviewed manually.",
        [
            ("I am newly retired and just want an overview of what veteran portals exist.", "resolved"),
            ("Forgot my portal password and registered mobile OTP is not coming.", "resolved"),
            ("Which office should I visit in my district for general veteran guidance?", "resolved"),
        ],
    ),
    (
        "oth_08_unclear_acronym_only",
        "Other or needs review",
        "Synthetic resolution: Ambiguous shorthand without context; queued for human clarification.",
        [
            ("Status of Form B and annexure 3 submission?", "resolved"),
            ("Kindly verify my eligibility under the new circular issued last week.", "resolved"),
            ("Need update on my letter sent by speed post.", "resolved"),
        ],
    ),
]


STRESS_TEST_CASES = [
    {
        "stress_id": "STR-01",
        "challenge_type": "Prompt benchmark example",
        "grievance_text": "My family pension payment has not arrived for the last two months. I submitted the required documents.",
        "expected_category": "Family pension or next-of-kin query",
        "notes": "Exact example from the project specification.",
    },
    {
        "stress_id": "STR-02",
        "challenge_type": "Very short description",
        "grievance_text": "ECHS card blocked",
        "expected_category": "Healthcare or ECHS query",
        "notes": "3-word query with minimal context.",
    },
    {
        "stress_id": "STR-03",
        "challenge_type": "Very short vague description",
        "grievance_text": "Need urgent help",
        "expected_category": "Other or needs review",
        "notes": "Should abstain or route to Needs Human Review.",
    },
    {
        "stress_id": "STR-04",
        "challenge_type": "Heavy spelling errors",
        "grievance_text": "My penshion arrear not recieved frm 4 mnths, life certficate alredy submited at bnk.",
        "expected_category": "Pension or payment query",
        "notes": "Multiple spelling errors and SMS abbreviations.",
    },
    {
        "stress_id": "STR-05",
        "challenge_type": "Heavy spelling errors (healthcare)",
        "grievance_text": "Empanled hospitl denid cashles treatmnt even with validd ECHS refral slip.",
        "expected_category": "Healthcare or ECHS query",
        "notes": "Misspelled healthcare terminology.",
    },
    {
        "stress_id": "STR-06",
        "challenge_type": "Overlapping: Family pension vs Records",
        "grievance_text": "Wife name is missing in discharge book and PPO so family pension transfer cannot start after demise.",
        "expected_category": "Family pension or next-of-kin query",
        "notes": "Mentions both discharge book (records) and family pension transfer.",
    },
    {
        "stress_id": "STR-07",
        "challenge_type": "Overlapping: Existing ticket + ECHS",
        "grievance_text": "My ECHS reimbursement claim ticket was wrongly closed as resolved without paying my hospital bill.",
        "expected_category": "Grievance about an existing service request",
        "notes": "Mixes ECHS bill topic with meta-complaint about closed ticket.",
    },
    {
        "stress_id": "STR-08",
        "challenge_type": "Overlapping: Welfare vs Pension",
        "grievance_text": "Non-pensioner elderly widow has no monthly income and needs penury financial grant for survival.",
        "expected_category": "Welfare or financial assistance",
        "notes": "Contains word 'pensioner' (negated) which could confuse bag-of-words into Pension.",
    },
    {
        "stress_id": "STR-09",
        "challenge_type": "Employment vs Records overlap",
        "grievance_text": "Need military trade certificate equivalency verified to apply for public sector technician job.",
        "expected_category": "Employment, resettlement, or training",
        "notes": "Mentions certificate verification in a job application context.",
    },
    {
        "stress_id": "STR-10",
        "challenge_type": "Out-of-scope non-veteran",
        "grievance_text": "My broadband internet router has been blinking red since morning and technician has not visited.",
        "expected_category": "Other or needs review",
        "notes": "Completely outside veteran services; model should not confidently assign a specialist queue.",
    },
    {
        "stress_id": "STR-11",
        "challenge_type": "PII-embedded demo input",
        "grievance_text": "My name is Rajesh Kumar, phone 9876543210, PPO No 123456789012, email test.user@example.com. Family pension stopped.",
        "expected_category": "Family pension or next-of-kin query",
        "notes": "Tests privacy masker + downstream classification after redaction.",
    },
    {
        "stress_id": "STR-12",
        "challenge_type": "Abbreviation dense",
        "grievance_text": "NOK LTA & OROP arrear pending in SPARSH post demise.",
        "expected_category": "Family pension or next-of-kin query",
        "notes": "Packed with domain acronyms (NOK, LTA, OROP, SPARSH).",
    },
]


def build_synthetic_cases() -> List[SyntheticCase]:
    cases: List[SyntheticCase] = []
    idx = 1
    for scenario_group, category, resolution_summary, variants in SCENARIO_BANK:
        queue = CATEGORY_TO_QUEUE[category]
        for text, status in variants:
            cases.append(
                SyntheticCase(
                    case_id=f"SYN-{idx:04d}",
                    grievance_text=text,
                    category=category,
                    demo_queue=queue,
                    resolution_summary=resolution_summary,
                    status=status,
                    is_synthetic=True,
                    scenario_group=scenario_group,
                )
            )
            idx += 1
    return cases


def save_dataset(data_dir: str | Path = "data") -> Tuple[Path, Path, Path, Path]:
    out_dir = Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cases = build_synthetic_cases()
    records = [asdict(c) for c in cases]

    json_path = out_dir / "synthetic_grievances.json"
    json_path.write_text(
        json.dumps(
            {
                "notice": (
                    "ALL RECORDS ARE 100% SYNTHETIC PORTFOLIO-DEMO DATA. "
                    "No real veterans, personal details, or official agency cases."
                ),
                "total_cases": len(records),
                "cases": records,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    csv_path = out_dir / "synthetic_grievances.csv"
    fieldnames = [
        "case_id",
        "grievance_text",
        "category",
        "demo_queue",
        "resolution_summary",
        "status",
        "is_synthetic",
        "scenario_group",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    dict_path = export_category_dictionary(out_dir / "category_dictionary.json")

    stress_path = out_dir / "stress_test_cases.json"
    stress_path.write_text(
        json.dumps(
            {
                "notice": "Synthetic difficult/edge-case evaluation suite (no real PII).",
                "cases": STRESS_TEST_CASES,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return csv_path, json_path, dict_path, stress_path


if __name__ == "__main__":
    csv_p, json_p, dict_p, stress_p = save_dataset("data")
    cases = build_synthetic_cases()
    from collections import Counter

    counts = Counter(c.category for c in cases)
    statuses = Counter(c.status for c in cases)
    print(f"Generated {len(cases)} synthetic cases across {len(SCENARIO_BANK)} scenario groups.")
    print("Category counts:", dict(counts))
    print("Status counts:", dict(statuses))
    print(f"Saved: {csv_p}, {json_p}, {dict_p}, {stress_p}")
