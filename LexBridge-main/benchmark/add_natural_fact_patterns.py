"""Generate 100 realistic, natural-language legal fact-pattern scenarios without section numbers.
Covers diverse white-collar, property, procedural, and statutory offenses across IPC and BNS.
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

# 25 realistic legal fact templates: each with 4 distinct natural phrasing variants
# (2 with pre-transition dates -> IPC gold; 2 with post-transition dates -> BNS gold)
TEMPLATES = [
    # 1. Cheating & Dishonest Inducement (IPC 420 <-> BNS 318)
    {
        "ipc": "IPC_420", "bns": "BNS_318", "cluster": "IPC_420_BNS_318",
        "variants": [
            ("On 14 March 2023, the accused falsely represented himself as a government recruitment director and collected Rs. 6 lakhs from the complainant under the promise of securing an official clerkship, issuing a counterfeit joining letter before disconnecting his phone.", "2023-03-14", "old"),
            ("On 10 November 2022, the promoter dishonestly induced 15 investors to deposit Rs. 50 lakhs into a fictitious real estate development scheme, promising double returns in 18 months, and subsequently absconded with the collected funds.", "2022-11-10", "old"),
            ("On 18 August 2024, the suspect contacted an elderly resident claiming to be a bank security manager and fraudulently induced the transfer of Rs. 3.5 lakhs into an untraceable digital wallet by deceptive promises of account verification.", "2024-08-18", "new"),
            ("On 12 January 2025, the vendor supplied substandard industrial piping while deceitfully billing for premium grade alloy, having forged certification seals to dishonestly secure the release of Rs. 18 lakhs in payment.", "2025-01-12", "new"),
        ]
    },
    # 2. Criminal Breach of Trust (IPC 406 <-> BNS 316)
    {
        "ipc": "IPC_406", "bns": "BNS_316", "cluster": "IPC_406_BNS_316",
        "variants": [
            ("On 5 February 2023, the complainant entrusted 50 kilograms of raw silver bullion to a jeweler for crafting temple ornaments, but the jeweler dishonestly pledged the bullion to a private financier and converted the proceeds to his personal use.", "2023-02-05", "old"),
            ("On 22 September 2022, an estate administrator entrusted with collecting rents from an ancestral commercial building dishonestly pocketed Rs. 12 lakhs without depositing the funds into the designated trust account.", "2022-09-22", "old"),
            ("On 5 September 2024, the warehouse logistics supervisor was entrusted with custody of 200 imported electronic tablets, but dishonestly removed 60 units from inventory and sold them secretly in unauthorized retail markets.", "2024-09-05", "new"),
            ("On 20 February 2025, an authorized corporate cashier received Rs. 8 lakhs in cash receipts from retail branches and, instead of depositing the money into the bank vault, converted the entire amount to his personal trading account.", "2025-02-20", "new"),
        ]
    },
    # 3. Simple Theft of Movable Property (IPC 379 <-> BNS 303)
    {
        "ipc": "IPC_379", "bns": "BNS_303", "cluster": "IPC_379_BNS_303",
        "variants": [
            ("On 19 April 2023, the accused took an unattended motorcycle parked outside a district court library and drove it away without the knowledge or consent of the rightful owner.", "2023-04-19", "old"),
            ("On 8 December 2022, the suspect slipped into an open office cabin during lunch hour, took three high-end company laptops from the conference table, and walked out unnoticed.", "2022-12-08", "old"),
            ("On 14 October 2024, the perpetrator approached a parked delivery van at a petrol station and dishonestly removed two sealed cartons of imported cosmetics from the unlatched cargo bed.", "2024-10-14", "new"),
            ("On 9 March 2025, the accused disconnected and carried away 40 meters of copper grounding cables from an electrical transformer yard without any lawful claim of right.", "2025-03-09", "new"),
        ]
    },
    # 4. Theft in Dwelling House / Building (IPC 380 <-> BNS 305)
    {
        "ipc": "IPC_380", "bns": "BNS_305", "cluster": "IPC_380_BNS_305",
        "variants": [
            ("On 25 January 2023, the accused entered the victim's residential apartment through an unlatched balcony door and stole gold jewelry and Rs. 40,000 in cash from a bedroom almirah.", "2023-01-25", "old"),
            ("On 16 June 2022, a domestic helper dishonestly took diamond earrings and expensive wristwatches from the master bedroom safe of the house where she was employed.", "2022-06-16", "old"),
            ("On 28 July 2024, an intruder climbed into the ground-floor living room of a residential bungalow at noon and carried away a leather briefcase containing Rs. 2.5 lakhs in cash.", "2024-07-28", "new"),
            ("On 4 November 2024, the accused walked into a closed pharmacy store through the rear residential quarters and stole pharmaceutical inventory and the cash counter balance.", "2024-11-04", "new"),
        ]
    },
    # 5. Extortion under Threat of Injury (IPC 384 <-> BNS 308)
    {
        "ipc": "IPC_384", "bns": "BNS_308", "cluster": "IPC_384_BNS_308",
        "variants": [
            ("On 3 May 2023, the accused sent recorded voice threats to a local shopkeeper stating that his commercial shop would be torched unless he delivered Rs. 50,000 in monthly protection cash.", "2023-05-03", "old"),
            ("On 18 October 2022, a gang leader put a civil contractor in fear of imminent physical injury to his staff, thereby dishonestly compelling the contractor to hand over Rs. 2 lakhs in cash.", "2022-10-18", "old"),
            ("On 12 September 2024, the accused threatened to release fabricated defamatory videos of the complainant unless he immediately executed a deed transferring title of his ancestral agricultural plot.", "2024-09-12", "new"),
            ("On 16 December 2024, the suspect cornered a college student and threatened severe academic ruin through false institutional complaints unless the student handed over Rs. 30,000 immediately.", "2024-12-16", "new"),
        ]
    },
    # 6. Criminal Trespass into Building / Land (IPC 447 <-> BNS 329)
    {
        "ipc": "IPC_447", "bns": "BNS_329", "cluster": "IPC_447_BNS_329",
        "variants": [
            ("On 11 February 2023, the accused broke the perimeter padlock of a private agricultural orchard with intent to commit mischief and occupied the storage shed against the watchman's orders.", "2023-02-11", "old"),
            ("On 15 July 2022, the suspects unlawfully entered a fenced private commercial plot with earth-moving equipment to intimidate the legal tenant and disrupt ongoing construction.", "2022-07-15", "old"),
            ("On 22 August 2024, six individuals forced their way into the corporate headquarters reception area past private security guards with intent to unlawfully obstruct executive personnel.", "2024-08-22", "new"),
            ("On 30 November 2024, an unauthorized group scaled the boundary wall of an educational institution after closing hours with intent to intimidate the campus administration.", "2024-11-30", "new"),
        ]
    },
    # 7. Lurking House-Trespass / Housebreaking by Night (IPC 457 <-> BNS 331)
    {
        "ipc": "IPC_457", "bns": "BNS_331", "cluster": "IPC_457_BNS_331",
        "variants": [
            ("On 29 March 2023, between midnight and 3 AM, the perpetrators cut the iron window bars of a locked grocery godown and entered the premises to commit theft.", "2023-03-29", "old"),
            ("On 14 November 2022, at 2 AM, the accused picked the deadbolt lock of an unoccupied dwelling house and entered silently while the neighborhood was asleep.", "2022-11-14", "old"),
            ("On 18 October 2024, at 1:30 AM, an intruder climbed onto the terrace of an electronics showroom, smashed the skylight glass, and lowered himself inside to loot inventory.", "2024-10-18", "new"),
            ("On 7 February 2025, at 3:15 AM, three burglars broke the shutter padlock of a commercial hardware store and sneaked inside under cover of darkness to remove power tools.", "2025-02-07", "new"),
        ]
    },
    # 8. Forgery of Official or Legal Documents (IPC 465 <-> BNS 336)
    {
        "ipc": "IPC_465", "bns": "BNS_336", "cluster": "IPC_465_BNS_336",
        "variants": [
            ("On 17 June 2023, the accused prepared a false agreement of sale by signing the forged signature of a deceased landowner to create an appearance of genuine title.", "2023-06-17", "old"),
            ("On 3 November 2022, a clerk altered the sanction amount on an official municipal sanction letter from Rs. 50,000 to Rs. 5,00,000 with intent to cause wrongful gain.", "2022-11-03", "old"),
            ("On 19 August 2024, the applicant generated a counterfeit educational degree certificate with forged signatures of the university registrar to obtain corporate employment.", "2024-08-19", "new"),
            ("On 24 January 2025, the accused altered the date and payment terms on a promissory note without the debtor's authorization in order to defeat the statute of limitations.", "2025-01-24", "new"),
        ]
    },
    # 9. Using Forged Document as Genuine (IPC 471 <-> BNS 340)
    {
        "ipc": "IPC_471", "bns": "BNS_340", "cluster": "IPC_471_BNS_340",
        "variants": [
            ("On 8 May 2023, the contractor submitted a forged bank guarantee certificate to the public works department knowing full well that no such bank guarantee had been issued.", "2023-05-08", "old"),
            ("On 12 December 2022, the applicant presented a forged inheritance pedigree certificate before the revenue tehsildar to claim mutation of title over ancestral land.", "2022-12-12", "old"),
            ("On 26 September 2024, the accused produced a fabricated non-encumbrance certificate before a commercial bank to fraudulently secure disbursement of a mortgage loan.", "2024-09-26", "new"),
            ("On 15 February 2025, a bidder tendered a forged performance audit report before the municipal tender board, dishonestly representing it as an authentic statutory audit.", "2025-02-15", "new"),
        ]
    },
    # 10. Cheating by Personation (IPC 419 <-> BNS 319)
    {
        "ipc": "IPC_419", "bns": "BNS_319", "cluster": "IPC_419_BNS_319",
        "variants": [
            ("On 21 January 2023, the accused arrived at an examination center posing as the registered candidate and attempted to write the competitive civil services examination under that false identity.", "2023-01-21", "old"),
            ("On 9 August 2022, the suspect wore an official postal uniform and falsely represented himself as a mail carrier to gain entry into residential homes and collect delivery charges.", "2022-08-09", "old"),
            ("On 14 July 2024, the accused dressed in police sub-inspector regalia and stopped vehicles at an interstate junction, falsely posing as a traffic officer to collect spot fines.", "2024-07-14", "new"),
            ("On 18 December 2024, the suspect pretended to be an income tax auditor and conducted an unauthorized inspection of a retail enterprise to demand settlement payments.", "2024-12-18", "new"),
        ]
    },
    # 11. Dishonestly Receiving Stolen Property (IPC 411 <-> BNS 317)
    {
        "ipc": "IPC_411", "bns": "BNS_317", "cluster": "IPC_411_BNS_317",
        "variants": [
            ("On 4 April 2023, a scrap dealer purchased 10 industrial generators at 15% of market value from known burglary suspects, knowing or having reason to believe the items were stolen.", "2023-04-04", "old"),
            ("On 19 October 2022, the accused took delivery of 4 stolen motorcycles and concealed them in his rural workshop without registration papers or purchase receipts.", "2022-10-19", "old"),
            ("On 25 August 2024, a gold trader accepted 300 grams of melted scrap jewelry without invoice or identification, having full knowledge that the gold had been stolen from a temple.", "2024-08-25", "new"),
            ("On 11 January 2025, the suspect acquired three high-end stolen smartphones from an unverified street seller at a fraction of their value, concealing them behind his store counter.", "2025-01-11", "new"),
        ]
    },
    # 12. Mischief Causing Damage to Property (IPC 426 <-> BNS 324)
    {
        "ipc": "IPC_426", "bns": "BNS_324", "cluster": "IPC_426_BNS_324",
        "variants": [
            ("On 16 February 2023, the accused deliberately severed the irrigation water supply pipe of a neighboring farm, destroying standing cash crops and causing loss exceeding Rs. 50,000.", "2023-02-16", "old"),
            ("On 27 September 2022, the suspect slashed the tires of six commercial transport trucks parked in a fleet yard to disrupt the company's delivery logistics.", "2022-09-27", "old"),
            ("On 10 September 2024, the accused poured industrial solvent into a community fish pond, causing wrongful damage to the fishery stock and rendering the water unusable.", "2024-09-10", "new"),
            ("On 8 December 2024, the perpetrators broke the masonry boundary wall and solar inverter panels of a newly constructed rural clinic out of local enmity.", "2024-12-08", "new"),
        ]
    },
    # 13. Criminal Intimidation (IPC 506 <-> BNS 351)
    {
        "ipc": "IPC_506", "bns": "BNS_351", "cluster": "IPC_506_BNS_351",
        "variants": [
            ("On 11 March 2023, the accused confronted a civil witness outside the court complex and threatened that his commercial enterprise would be destroyed if he gave testimony.", "2023-03-11", "old"),
            ("On 6 August 2022, the landlord barged into a tenant's office and threatened to have him physically driven out of town unless he agreed to vacate the premises immediately.", "2022-08-06", "old"),
            ("On 17 August 2024, the suspect issued continuous threatening calls to a real estate surveyor, threatening injury to his reputation and business unless land demarcation was halted.", "2024-08-17", "new"),
            ("On 22 January 2025, the accused publicly threatened a municipal auditor with dire personal consequences if he submitted an adverse financial audit report.", "2025-01-22", "new"),
        ]
    },
    # 14. Defamation by False Imputation (IPC 500 <-> BNS 356)
    {
        "ipc": "IPC_500", "bns": "BNS_356", "cluster": "IPC_500_BNS_356",
        "variants": [
            ("On 24 April 2023, the accused printed and distributed hundreds of flyers falsely alleging that a respected local school principal had embezzled institution scholarship funds.", "2023-04-24", "old"),
            ("On 18 November 2022, the complainant was targeted by public speeches in which the speaker knowingly made false imputations of moral turpitude with intent to harm his professional reputation.", "2022-11-18", "old"),
            ("On 29 August 2024, the suspect published fabricated allegations on an internet forum accusing a certified public accountant of running fraudulent tax evasion schemes.", "2024-08-29", "new"),
            ("On 14 February 2025, the accused published defamatory pamphlets containing false claims of bankruptcy and criminal misconduct against a local merchant.", "2025-02-14", "new"),
        ]
    },
    # 15. Fabricating False Evidence / Perjury (IPC 193 <-> BNS 229)
    {
        "ipc": "IPC_193", "bns": "BNS_229", "cluster": "IPC_193_BNS_229",
        "variants": [
            ("On 15 January 2023, the witness intentionally gave false sworn testimony during a civil partition trial regarding the execution of a disputed registered will.", "2023-01-15", "old"),
            ("On 4 October 2022, the accused fabricated an official cash register ledger containing false entries and produced it in judicial proceedings to support a false claim.", "2022-10-04", "old"),
            ("On 21 September 2024, a deponent knowingly submitted a false affidavit in high court appellate proceedings stating that he had never received statutory notice.", "2024-09-21", "new"),
            ("On 3 March 2025, the accused produced a fabricated rent receipt in rent tribunal proceedings, knowing that the document had been created solely to mislead the presiding judge.", "2025-03-03", "new"),
        ]
    },
    # 16. Disobedience to Lawful Order Promulgated by Public Servant (IPC 188 <-> BNS 223)
    {
        "ipc": "IPC_188", "bns": "BNS_223", "cluster": "IPC_188_BNS_223",
        "variants": [
            ("On 12 February 2023, the accused held an unauthorized commercial procession in direct defiance of a prohibitory order duly promulgated by the District Magistrate under section 144.", "2023-02-12", "old"),
            ("On 25 July 2022, a factory manager operated heavy stone-crushing equipment during a statutory emergency pollution curfew promulgated by the district collector.", "2022-07-25", "old"),
            ("On 19 July 2024, the organizers conducted a large assembly with public sound amplification in deliberate violation of an executive order banning gatherings near a heritage monument.", "2024-07-19", "new"),
            ("On 18 November 2024, a commercial banquet hall operator hosted an event past midnight in direct violation of a municipal regulatory notification issued by the police commissioner.", "2024-11-18", "new"),
        ]
    },
    # 17. Unlawful Assembly (IPC 143 <-> BNS 189)
    {
        "ipc": "IPC_143", "bns": "BNS_189", "cluster": "IPC_143_BNS_189",
        "variants": [
            ("On 28 May 2023, eight persons assembled outside a municipal tax office with the common object of forcibly preventing tax collectors from executing their lawful duties.", "2023-05-28", "old"),
            ("On 9 September 2022, an assembly of six individuals armed with wooden clubs gathered outside a private hospital to unlawfully obstruct the medical staff.", "2022-09-09", "old"),
            ("On 15 August 2024, seven individuals gathered at a toll plaza with the common intention of forcibly locking down the gates and preventing collection of lawful toll fees.", "2024-08-15", "new"),
            ("On 10 January 2025, a group of nine persons assembled outside an industrial plant with the common object of unlawfully blocking transit vehicles from entering the gates.", "2025-01-10", "new"),
        ]
    },
    # 18. Causing Disappearance of Evidence (IPC 201 <-> BNS 238)
    {
        "ipc": "IPC_201", "bns": "BNS_238", "cluster": "IPC_201_BNS_238",
        "variants": [
            ("On 19 March 2023, knowing that an accounting fraud had been committed, the company clerk shredded the original duplicate invoices to screen the offender from legal punishment.", "2023-03-19", "old"),
            ("On 14 October 2022, the accused wiped computer hard drives containing audit trails of embezzled funds with the intention of screening his associate from prosecution.", "2022-10-14", "old"),
            ("On 30 July 2024, the suspect removed CCTV server storage units from a warehouse where unauthorized goods had been offloaded to conceal the evidence from investigators.", "2024-07-30", "new"),
            ("On 22 December 2024, an administrative assistant burned consignment manifests in a furnace with intent to cause disappearance of evidence of a customs smuggling operation.", "2024-12-22", "new"),
        ]
    },
    # 19. Criminal Conspiracy to Commit Economic Offence (IPC 120B <-> BNS 61)
    {
        "ipc": "IPC_120B", "bns": "BNS_61", "cluster": "IPC_120B_BNS_61",
        "variants": [
            ("On 7 June 2023, three procurement officers entered into a secret agreement to rig official government tenders by submitting synchronized cover bids for mutual profit.", "2023-06-07", "old"),
            ("On 11 January 2023, two loan officers conspired with a property evaluator to approve mortgages against fictitious land parcels, agreeing to split the disbursed funds.", "2023-01-11", "old"),
            ("On 8 August 2024, four partners hatched an agreement to create fictitious shell companies to siphon off subsidized agricultural export grants.", "2024-08-08", "new"),
            ("On 17 November 2024, two IT administrators entered into an illicit agreement to install unauthorized data extraction scripts across corporate payroll databases.", "2024-11-17", "new"),
        ]
    },
    # 20. Rash or Negligent Act Endangering Life / Highway Navigation (IPC 279 <-> BNS 281)
    {
        "ipc": "IPC_279", "bns": "BNS_281", "cluster": "IPC_279_BNS_281",
        "variants": [
            ("On 12 April 2023, a driver navigated a loaded commercial tipper at excessive speed on the wrong side of a busy urban roadway in a manner so rash as to endanger human life.", "2023-04-12", "old"),
            ("On 30 December 2022, the accused drove a motor car at breakneck speed through a pedestrian marketplace, narrowly missing multiple pedestrians on the sidewalk.", "2022-12-30", "old"),
            ("On 4 August 2024, a private bus operator drove recklessly on a congested city flyover, overtaking on blind curves in a manner endangering public safety.", "2024-08-04", "new"),
            ("On 9 January 2025, the accused drove an overloaded transport truck through an active school crossing zone without braking, directly endangering crossing pedestrians.", "2025-01-09", "new"),
        ]
    },
    # 21. Obstructing Public Way / Nuisance (IPC 283 <-> BNS 285)
    {
        "ipc": "IPC_283", "bns": "BNS_285", "cluster": "IPC_283_BNS_285",
        "variants": [
            ("On 22 May 2023, a merchant dumped three truckloads of construction gravel across a public arterial street, causing danger and complete obstruction to public transit.", "2023-05-22", "old"),
            ("On 15 October 2022, the accused erected an unauthorized commercial scaffolding across a busy public sidewalk, forcing pedestrians to walk into oncoming vehicular traffic.", "2022-10-15", "old"),
            ("On 11 September 2024, the owner of a warehouse parked unserviced cargo trailers across a dual-carriageway road, creating hazardous obstruction for vehicular traffic.", "2024-09-11", "new"),
            ("On 14 December 2024, the contractor piled steel girders across an urban access road without lighting or warnings, causing danger of collision to night travelers.", "2024-12-14", "new"),
        ]
    },
    # 22. Public Nuisance (IPC 268 <-> BNS 270)
    {
        "ipc": "IPC_268", "bns": "BNS_270", "cluster": "IPC_268_BNS_270",
        "variants": [
            ("On 18 February 2023, an industrial plant operator released untreated chemical effluent into an open residential storm drain, causing common injury and danger to public health.", "2023-02-18", "old"),
            ("On 3 November 2022, a scrap dealer burned synthetic chemical insulation in an open suburban lot, producing hazardous toxic smoke that caused widespread community distress.", "2022-11-03", "old"),
            ("On 6 August 2024, a dairy owner discharged livestock slurry into an urban municipal park, causing an offensive public nuisance to neighboring citizens.", "2024-08-06", "new"),
            ("On 20 January 2025, the accused accumulated decomposing organic waste on an open public thoroughfare, creating common danger and annoyance to neighborhood residents.", "2025-01-20", "new"),
        ]
    },
    # 23. False Declaration in Judicial Context (IPC 199 <-> BNS 232)
    {
        "ipc": "IPC_199", "bns": "BNS_232", "cluster": "IPC_199_BNS_232",
        "variants": [
            ("On 29 January 2023, the deponent made a declaration under verification before a land acquisition tribunal stating he held clear title, knowing that his title had been revoked.", "2023-01-29", "old"),
            ("On 14 August 2022, an insolvency petitioner declared under oath that he had disclosed all bank accounts, knowingly concealing two offshore savings accounts.", "2022-08-14", "old"),
            ("On 16 October 2024, the applicant filed a sworn declaration before a municipal licensing authority asserting full environmental compliance, knowing the statement was false.", "2024-10-16", "new"),
            ("On 19 February 2025, the accused signed a verified statutory disclosure declaring that no prior litigation was pending, knowing of an active civil injunction.", "2025-02-19", "new"),
        ]
    },
    # 24. Forgery for Purpose of Cheating (IPC 468 <-> BNS 338)
    {
        "ipc": "IPC_468", "bns": "BNS_338", "cluster": "IPC_468_BNS_338",
        "variants": [
            ("On 11 May 2023, the accused forged a commercial power of attorney in his own name intending that it should be used to cheat prospective land purchasers.", "2023-05-11", "old"),
            ("On 20 October 2022, a loan broker forged an employer salary certificate and tax clearance sheet intending to use the false records to cheat a housing finance firm.", "2022-10-20", "old"),
            ("On 27 July 2024, the suspect manufactured a forged corporate allotment letter intending to use it to deceive retail buyers into parting with deposit funds.", "2024-07-27", "new"),
            ("On 12 November 2024, the accused created a counterfeit government invoice voucher intending that it should be used to cheat a regional supplier into releasing goods.", "2024-11-12", "new"),
        ]
    },
    # 25. Negligent Conduct with Respect to Machinery (IPC 287 <-> BNS 289)
    {
        "ipc": "IPC_287", "bns": "BNS_289", "cluster": "IPC_287_BNS_289",
        "variants": [
            ("On 9 March 2023, a workshop supervisor knowingly operated an unshielded high-pressure boiler in a crowded market zone in a negligent manner endangering public safety.", "2023-03-09", "old"),
            ("On 16 December 2022, a crane operator operated an uncertified hydraulic hoist near a public walkway without safety barricades, causing concrete blocks to fall onto the road.", "2022-12-16", "old"),
            ("On 14 September 2024, a facility engineer left an automated conveyor belt running unattended without emergency cutoff switches in an area open to visiting public.", "2024-09-14", "new"),
            ("On 11 February 2025, the contractor operated an ungrounded industrial welding generator amidst open petroleum storage drums in a manner endangering human safety.", "2025-02-11", "new"),
        ]
    },
]


def generate_100_fact_patterns() -> list[dict]:
    items = []
    q_num = 1
    for tpl in TEMPLATES:
        ipc_id = tpl["ipc"]
        bns_id = tpl["bns"]
        cluster_id = tpl["cluster"]

        for q_text, date_str, era in tpl["variants"]:
            gold_sec = ipc_id if era == "old" else bns_id
            distractor = bns_id if era == "old" else ipc_id
            qid = f"FAC-{q_num:04d}"

            item = {
                "qid": qid,
                "category": "fact_pattern",
                "template_id": "natural_paraphrase",
                "question": q_text,
                "status": "draft",
                "labels": "silver",
                "split": "test" if q_num % 2 == 0 else "dev",
                "gold_section": gold_sec,
                "distractor_section": distractor,
                "gold_docs": [],
                "distractor_docs": [],
                "gold_governing": era,
                "offence_date": date_str,
                "cluster": cluster_id,
            }
            items.append(item)
            q_num += 1

    return items


def main():
    items = generate_100_fact_patterns()
    print(f"Generated {len(items)} natural fact-pattern questions.")

    # 1. Update data/benchmark_real/lexbridge_qa_sample.jsonl
    real_sample_path = Path("data/benchmark_real/lexbridge_qa_sample.jsonl")
    existing_sample = []
    if real_sample_path.exists():
        with open(real_sample_path, "r", encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                # Keep existing non-fact_pattern rows
                if d.get("category") != "fact_pattern":
                    existing_sample.append(d)

    combined_sample = existing_sample + items
    # Use cluster-based split assignment to ensure 0 dev/test section leakage
    from benchmark.generate_candidates import assign_cluster_splits
    assign_cluster_splits(combined_sample)

    with open(real_sample_path, "w", encoding="utf-8") as f:
        for it in combined_sample:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"Updated {real_sample_path}: {len(combined_sample)} total items (470 base + 100 fact patterns).")

    # 2. Update candidates.jsonl in benchmark_real
    candidates_path = Path("data/benchmark_real/candidates.jsonl")
    with open(candidates_path, "w", encoding="utf-8") as f:
        for it in combined_sample:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"Updated {candidates_path}: {len(combined_sample)} total candidates.")

    # 3. Export blank annotation sheets for human annotators
    import subprocess
    subprocess.run(["python", "benchmark/export_annotation_sheets.py"], check=True)
    print("Exported updated blank annotation sheets.")


if __name__ == "__main__":
    main()
