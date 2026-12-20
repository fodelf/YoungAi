#!/usr/bin/env python3
"""Generate 85 original 10-option Beyond-FP Law/Business MCQs (73 train + 12 probe) + disjoint few-shot pool."""
import json
import math
import os
import random
from v7_common import HF_DIR, V7_DIR, load_forbidden, load_qwen4_tokenizer, ngrams

LETTERS = "ABCDEFGHIJ"


def shuffle_mcq(key: str, category: str, question: str, options: list[str], correct_idx: int, analysis: str) -> dict:
    assert len(options) == 10 and 0 <= correct_idx < 10
    assert len(set(options)) == 10, f"Duplicate option in {key}"
    rng = random.Random(key)
    perm = list(range(10))
    rng.shuffle(perm)
    shuf = [options[i] for i in perm]
    letter = LETTERS[perm.index(correct_idx)]
    return {
        "id": key,
        "category": category,
        "question": question.strip(),
        "options": shuf,
        "correct_text": options[correct_idx],
        "expected": letter,
        "analysis": analysis.strip(),
    }


def fmt_q_block(item: dict, prefix_lbl: str = "Question") -> str:
    opts = "\n".join(f"({LETTERS[i]}) {opt}" for i, opt in enumerate(item["options"]))
    return f"{prefix_lbl}: {item['question']}\nOptions:\n{opts}"


def fmt_multi_turn(item: dict, shots: list[dict], split: str) -> tuple[str, str]:
    cat = item["category"]
    if split == "probe":
        instr = (
            f"Multiple-choice problems on {cat} (10 options A-J). "
            'Reason decisively step by step and conclude with "The answer is (X)".'
        )
    else:
        instr = (
            f"The following are multiple choice questions (with answers) about {cat}. "
            'Think step by step and then finish your answer with "The answer is (X)" where X is the correct option letter.'
        )

    parts = ["<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"]
    shot_lbl = "Case" if split == "probe" else "Question"
    for i, s in enumerate(shots):
        qb = fmt_q_block(s, prefix_lbl=shot_lbl)
        u_txt = f"{instr}\n\n{qb}" if i == 0 else qb
        a_txt = f"{s['analysis']}\nChosen letter: ({s['expected']})" if split == "probe" else f"{s['analysis']} The answer is ({s['expected']})"
        parts.append(f"<|im_start|>user\n{u_txt}<|im_end|>\n")
        parts.append(f"<|im_start|>assistant\n<think></think>{a_txt}<|im_end|>\n")

    t_qb = fmt_q_block(item)
    if shots:
        if split == "probe":
            u_final = f'{t_qb}\n\nAnalyze the controlling rule or formula concisely and conclude with "The answer is (X)".'
        else:
            u_final = f'{t_qb}\n\nThink step by step and then finish your answer with "The answer is (X)" where X is the correct option letter.'
    else:
        u_final = f"{instr}\n\n{t_qb}"
    parts.append(f"<|im_start|>user\n{u_final}<|im_end|>\n<|im_start|>assistant\n<think>")
    prefix = "".join(parts)

    letter = item["expected"]
    text = (
        f"Let's analyze this {cat} question directly.\n"
        f"{item['analysis']}\n"
        f"Therefore, option ({letter}) is strictly correct.</think>"
        f"{item['analysis']}\n\nThe answer is ({letter})"
    )
    return prefix, text


def build_law_items() -> tuple[list[dict], list[dict], list[dict]]:
    """Return (train_41, probe_7, law_shots_5)."""
    # 5 disjoint shot exemplars (3 for train few-shot, 2 for probe few-shot)
    shots_raw = [
        ("LS_TR1", "law",
         "Under UCC Article 2, when is a merchant's written offer to buy or sell goods irrevocable without consideration?",
         [
             "When signed in a writing that gives assurance it will be held open, for up to 3 months.",
             "Whenever the offeree relies orally for 10 months.",
             "Only when sealed under common-law wax seal.",
             "Whenever an auctioneer announces 'with reserve.'",
             "Only if the offeree pays a nominal $1 deposit.",
             "Only for real estate leases under $500.",
             "Never; all offers are revocable without consideration.",
             "For up to 2 years automatically for all merchants.",
             "Only when sent by certified postal mail.",
             "Only after partial payment is accepted.",
         ], 0,
         "Under UCC 2-205, a signed written firm offer by a merchant giving assurance it remains open is irrevocable without consideration for the stated time, capped at 3 months."),
        ("LS_TR2", "law",
         "Which privilege protects confidential communications between spouses made during marriage even after divorce?",
         [
             "The confidential marital communications privilege, held by both spouses.",
             "The spousal testimonial privilege in civil tort suits only.",
             "The attorney-client privilege.",
             "The priest-penitent privilege.",
             "The executive deliberation privilege.",
             "The work-product immunity doctrine.",
             "The Fifth Amendment act-of-production rule.",
             "The learned-treatise hearsay exception.",
             "The business-records authentication rule.",
             "The shop-book statutory immunity.",
         ], 0,
         "Confidential marital communications privilege covers private statements made during marriage and survives divorce (unlike spousal testimonial immunity, which ends on divorce)."),
        ("LS_TR3", "law",
         "Under federal diversity jurisdiction, complete diversity exists when:",
         [
             "No plaintiff shares state citizenship with any defendant at the time of filing.",
             "At least one plaintiff differs in citizenship from one defendant.",
             "The amount in controversy exceeds $10,000.",
             "A federal question appears as an anticipated defense.",
             "Both parties stipulate to federal subject-matter jurisdiction.",
             "One party resides temporarily in a hotel for 3 days.",
             "A corporation is sued exclusively where it bought supplies once.",
             "All defendants reside in a single foreign city.",
             "Only equitable relief under $5,000 is requested.",
             "The state court judge transfers the docket voluntarily.",
         ], 0,
         "Under Strawbridge v. Curtiss and 28 U.S.C. 1332, complete diversity requires every plaintiff to be a citizen of a different state from every defendant, with >$75,000 in controversy."),
        ("LS_PR1", "law",
         "Under modern Fourth Amendment law, an officer may conduct a brief investigatory stop without probable cause when the officer has:",
         [
             "Specific, articulable facts establishing reasonable suspicion of criminal activity.",
             "An uncorroborated anonymous tip with no predictive detail.",
             "Mere subjective hunch based on neighborhood crime statistics alone.",
             "A civil subpoena issued by a private arbitrator.",
             "Consent only after handcuffs are already applied.",
             "A municipal parking ordinance.",
             "Grand jury immunity for the suspect.",
             "A preponderance of civil damages.",
             "Strict liability tort notice.",
             "Post-arrest Miranda waiver only.",
         ], 0,
         "Under Terry v. Ohio, brief investigatory detentions require reasonable suspicion grounded in specific articulable facts, less than probable cause but more than a bare hunch."),
        ("LS_PR2", "law",
         "In tort law, res ipsa loquitur allows a plaintiff to reach a jury on negligence without direct proof of breach when the injury:",
         [
             "Ordinarily does not occur without negligence and stems from an instrumentality under defendant's exclusive control.",
             "Involves an intentional battery committed by an independent stranger.",
             "Arises solely from wild animal ownership under strict liability.",
             "Was fully caused by plaintiff's own superseding criminal act.",
             "Occurred 20 years after the statute of limitations expired.",
             "Is strictly limited to libel per se claims.",
             "Involves non-justiciable political questions.",
             "Requires clear and convincing proof of actual malice.",
             "Results from an unavoidable act of God with zero human control.",
             "Is barred by sovereign immunity under all statutes.",
         ], 0,
         "Res ipsa loquitur permits an inference of negligence when the accident is of a kind rarely occurring sans negligence and other responsible causes are sufficiently eliminated."),
    ]
    shots = [shuffle_mcq(*r) for r in shots_raw]

    # 41 train Law + 7 probe Law = 48
    law_raw = [
        # Contracts (7 train + 1 probe)
        ("BL01", "train",
         "A wholesaler and retailer (both merchants) signed a contract for 1,000 widgets at $12 each. Before delivery, market prices plunged, and the wholesaler threatened to withhold delivery unless the retailer signed a written modification raising the price to $16. Facing urgent customer deadlines and no alternative supplier, the retailer signed under protest. Is the modification enforceable under UCC 2-209?",
         [
             "No, because under UCC 2-209, although no consideration is needed, modifications must meet the test of good faith—extorting an unjustified price hike breaches commercial reasonableness.",
             "Yes, because UCC 2-209 makes every signed written modification strictly enforceable regardless of good faith.",
             "No, because all UCC modifications require fresh monetary consideration.",
             "Yes, solely because the retailer failed to file an immediate lawsuit before signing.",
             "No, because widgets are intangible services excluded from Article 2.",
             "Yes, under the common-law preexisting duty exception for merchant coercion.",
             "No, because all price modifications must be approved by a state commerce board.",
             "Yes, because protest under UCC 1-308 voids only future contracts, never present price increases.",
             "No, because the parol evidence rule forbids any post-formation written changes.",
             "Yes, provided the modification occurred within 10 days of original formation.",
         ], 0,
         "UCC 2-209 dispenses with consideration for modifications, yet Official Comment 2 strictly requires good faith: extorting a hike without an objective market shift is unenforceable."),
        ("BL02", "train",
         "A homeowner hired a contractor to remodel a kitchen for $30,000, specifying 'CopperMax grade-A piping.' The contractor mistakenly installed 'BrassLine grade-A piping' of equal durability and market value. Replacing it would require tearing out finished marble walls costing $18,000, whereas the market value difference is zero. What remedy is most appropriate?",
         [
             "Diminution in value (here nominal/zero), because cost of completion is grossly disproportionate to economic waste when breach was inadvertent.",
             "Full $18,000 tear-out damages automatically, regardless of economic waste.",
             "Complete forfeiture of the contractor's entire $30,000 payment under perfect tender.",
             "Punitive treble damages for negligent pipe selection.",
             "Specific performance requiring demolition within 48 hours.",
             "Quasi-contract restitution of double the contractor's profit.",
             "Automatic criminal conversion sanctions.",
             "Cancellation of the homeowner's real property deed.",
             "Liquidated damages of 50% of total home equity.",
             "Rescission with full loss-of-society damages.",
         ], 0,
         "Under Jacob & Youngs v. Kent, when an inadvertent variance is substantially performed and replacement would cause gross economic waste, damages equal diminution in value rather than tear-out cost."),
        ("BL03", "train",
         "A manufacturer contracted to ship 200 laptops 'F.O.B. Seller's Factory.' The seller properly loaded conforming laptops onto an independent common carrier, notified the buyer, and handed over the bill of lading. In transit, a highway fire destroyed all laptops without fault by either party. Who bears the risk of loss?",
         [
             "The buyer, because under a shipment contract (F.O.B. seller's location), risk of loss passes to the buyer once Seller duly delivers goods to the carrier.",
             "The seller, because risk always stays with the seller until physical unloading at Buyer's dock.",
             "The seller, unless the buyer explicitly waived insurance in notarized writing.",
             "Split 50/50 between seller and buyer under UCC comparative fault rules.",
             "The buyer only if the buyer personally drove the freight truck.",
             "The seller, because non-merchant buyers never assume transit risk.",
             "Neither party, because destruction in transit voids the buyer's payment duty under UCC 2-613.",
             "The seller, because handing over a bill of lading converts a shipment contract into a destination contract.",
             "The buyer solely if title was never transferred by deed.",
             "The seller automatically whenever cargo value exceeds $500.",
         ], 0,
         "UCC 2-509(1)(a) places risk of loss on the buyer once goods are duly delivered to the carrier under an 'F.O.B. place of shipment' contract."),
        ("BL04", "train",
         "An art dealer contracted to sell a specific, one-of-a-kind oil painting to a museum. Before title passed or delivery occurred, an electrical storm burned down the gallery and destroyed the painting without fault by either party. What is the legal effect under UCC 2-613?",
         [
             "The contract is avoided, excusing both the dealer from delivering and the museum from paying.",
             "The dealer must pay full expectation damages for failing to locate an identical painting.",
             "The museum must still pay the full contract price while bearing the fire loss.",
             "The museum may demand specific performance of a different artist's canvas at half price.",
             "The dealer must paint a replacement within 60 days.",
             "Risk of loss shifted to the museum when the contract was signed.",
             "Only the museum is excused; the dealer still owes consequential damages.",
             "The contract automatically converts into an option on future estate sales.",
             "UCC 2-613 applies strictly to fungible grain and never to identified artwork.",
             "Both parties must split the destroyed painting's insured value evenly.",
         ], 0,
         "Under UCC 2-613, when identified unique goods suffer total casualty without fault before risk of loss passes, the contract is avoided and both parties are discharged."),
        ("BL05", "train",
         "A debtor owed a bank $5,000 on an undisputed, matured debt. When $5,000 came due, the debtor mailed a $3,200 check marked 'Paid in Full' in bold ink, which the bank cashed while endorsing 'Under Protest.' May the bank recover the remaining $1,800?",
         [
             "Yes, because payment of a lesser sum on an undisputed, liquidated debt lacks consideration and creates no valid accord and satisfaction.",
             "No, because cashing any check marked 'Paid in Full' bars further collection even for undisputed liquidated debts.",
             "No, because adding 'Under Protest' is ineffective under UCC 1-308.",
             "Yes, solely because banks are exempt from all accord-and-satisfaction rules.",
             "No, because a 36% discount is presumed reasonable under the Statute of Frauds.",
             "Yes, only if the bank returns the $3,200 within 24 hours.",
             "No, because promissory estoppel turns partial checks into full releases.",
             "Yes, because checks under $10,000 never operate as settlements.",
             "No, because commercial debtors are protected by main-purpose immunity.",
             "Yes, solely through a criminal fraud prosecution.",
         ], 0,
         "Foakes v. Beer and UCC 3-311 require a bona fide dispute or unliquidated claim for accord and satisfaction; paying less than an undisputed liquidated sum supplies no consideration."),
        ("BL06", "train",
         "Owner wrote to Buyer: 'I offer to sell Blackacre for $250,000, keep open until Friday.' On Wednesday, Owner sold Blackacre to Third Party, and Buyer learned of that sale reliably from a neighbor on Wednesday afternoon. On Thursday morning, Buyer hand-delivered a written acceptance to Owner. Was a contract formed?",
         [
             "No, because Buyer acquired reliable information from a third party that Owner took definite action inconsistent with keeping the offer open, causing indirect revocation.",
             "Yes, because an offer stated open until Friday is strictly irrevocable even without consideration or option money.",
             "Yes, because revocations are valid only if spoken directly face-to-face by the offeror.",
             "No, solely because hand-delivery is slower than overnight courier under the mailbox rule.",
             "Yes, because Third Party did not record the deed prior to Thursday morning.",
             "No, because land sales under $500,000 violate the common-law mirror rule.",
             "Yes, because indirect revocation applies only to UCC goods and never to real estate.",
             "No, because offers open for 5 days expire automatically within 48 hours.",
             "Yes, unless Third Party also notified Buyer in writing.",
             "No, because uncommunicated mental intent alone revokes real estate offers.",
         ], 0,
         "Under Dickinson v. Dodds, a revocable offer is indirectly revoked when the offeree receives reliable information from a third source that the offeror sold the property to another."),
        ("BL07", "train",
         "A caterer agreed to supply food for an outdoor wedding. One party misidentified the venue zip code cleanly, while both reasonably understood 'June 14' to mean different dates because a typo dropped the year and two Saturday June 14ths existed. Neither party knew the other's meaning. What result under Peerless principles?",
         [
             "No contract was formed because each party attached a materially different meaning to an ambiguous term without fault.",
             "The contract enforces whichever party's subjective calendar is older.",
             "A contract is formed at the mean market catering rate plus 15% interest.",
             "The party who drafted fewer emails always wins under contra proferentem.",
             "Specific performance forces two separate weddings.",
             "The contract is voidable solely at the caterer's unilateral option via punitive forfeiture.",
             "Strict tort liability shifts damages to the postal service.",
             "A contract exists because subjective intent is totally ignored even under latent ambiguity.",
             "Only nominal damages of $1 are awarded for mutual breach.",
             "The Statute of Frauds converts the ambiguity into a merchant firm offer.",
         ], 0,
         "Under Raffles v. Wichelhaus and Restatement §20, when neither party knows or has reason to know of the other's different meaning for a materially ambiguous term, no mutual assent exists."),
        # Torts (7 train + 1 probe)
        ("BL08", "train",
         "A driver negligently ran a red light and struck a pedestrian, fracturing the pedestrian's ankle. Unknown to anyone, the pedestrian had a rare brittle-bone condition, so the minor collision caused catastrophic spinal injury costing $400,000 instead of $15,000. How much may the pedestrian recover in proximate-cause jurisdictions?",
         [
             "The full $400,000, because under the eggshell-skull rule a tortfeasor takes the victim as found once negligent physical impact is foreseeable.",
             "Only $15,000, because the extent of catastrophic spinal damage was unforeseeable.",
             "$0, because preexisting genetic conditions are an intervening superseding cause.",
             "At most $200,000 under automatic 50% eggshell apportionment.",
             "Only medical expenses above $385,000.",
             "Full $400,000 only if the driver personally knew about the bone disorder before impact.",
             "Zero unless strict liability for ultrahazardous driving applies.",
             "Only punitive damages without compensatory recovery.",
             "Half of $400,000 because the condition predated the crash.",
             "Only property damage to clothing.",
         ], 0,
         "Under the eggshell-plaintiff rule, once the type of harm (physical injury from collision) is foreseeable, defendant is liable for the full extent of injury regardless of unforeseeable fragility."),
        ("BL09", "train",
         "A city ordinance requires landlords to keep exterior stairs lit after sunset strictly to protect tenants from tripping in the dark. One night a bulb burned out due to landlord's neglect; a burglar sneaking up to break in tripped on an unlit step, and a neighbor's cat ran off. Can a neighbor recover for negligence per se when suing for the runaway cat caused by noise from the burglar's fall?",
         [
             "No, because negligence per se applies only when the plaintiff is within the class of persons protected AND the harm matches the hazard the statute was enacted to prevent.",
             "Yes, because any violation of any municipal ordinance creates absolute liability to the entire world.",
             "Yes, solely because pets count as statutory third-party beneficiaries.",
             "No, only because negligence per se never applies to lighting ordinances.",
             "Yes, under strict liability for residential electrical fixtures.",
             "No, solely because cats are wild animals ferae naturae.",
             "Yes, provided the cat had monetary value over $500.",
             "Yes, under transferred-intent trespass rules.",
             "No, solely because landlords owe zero duties to anyone on exterior stairs.",
             "Yes, under the main-purpose exception.",
         ], 0,
         "Restatement of Torts negligence per se requires both class-of-person fit (lawful stairwell users) and type-of-harm fit (tripping injury, not startled escaping pets)."),
        ("BL10", "train",
         "A blasting contractor detonated dynamite to excavate a highway cut in a populated area, exercising the utmost care. Flying rock shattered a homeowner's greenhouse half a mile away. On what tort theory is the contractor liable?",
         [
             "Strict liability for abnormally dangerous activity, because blasting carries a high degree of serious harm uneliminable by reasonable care.",
             "Zero liability, because exercising utmost care defeats all tort claims.",
             "Negligence per se only if explosives lacked shipping labels.",
             "Intentional battery transferred from the rock.",
             "Assumption of risk solely because the homeowner lived near a road.",
             "Attractive nuisance.",
             "Private necessity paying zero property damages.",
             "Defamation per quod.",
             "Respondeat superior without underlying tort.",
             "No-fault workers' compensation.",
         ], 0,
         "Blasting is the classic abnormally dangerous activity subject to strict liability even when performed with maximal care."),
        ("BL11", "train",
         "While delivering parcels in a company van on his normal route, a driver briefly detoured two blocks to grab lunch, then turned back toward his next stop and negligently rear-ended a car before rejoining the main avenue. Is the employer vicariously liable?",
         [
             "Yes, because a minor deviation ('detour') closely connected in time and space to the route remains within the scope of employment, especially when returning to work.",
             "No, because any personal errand of any distance is an automatic 'frolic' severing respondeat superior.",
             "Yes, solely under strict liability for motor vehicles.",
             "No, because employers are liable only for intentional torts by drivers.",
             "Yes, only if the employer ordered that specific lunch restaurant.",
             "No, because rear-end collisions violate company safety manuals.",
             "Only if the driver was paid on commission rather than hourly.",
             "No, under charitable-immunity doctrine.",
             "Yes, solely under res ipsa loquitur.",
             "No, unless the van carried hazardous explosives.",
         ], 0,
         "Under respondeat superior, a slight spatial/temporal detour (especially while returning to the route) stays within employment scope, unlike a major independent frolic."),
        ("BL12", "train",
         "In a pure comparative negligence jurisdiction, a plaintiff suffered $100,000 in damages from a crash where a jury found the plaintiff 70% at fault and the defendant 30% at fault. How much does the plaintiff recover from the defendant?",
         [
             "$30,000, because pure comparative fault reduces recovery by plaintiff's fault share without any 50% cutoff bar.",
             "$0, because plaintiff exceeded 50% fault.",
             "$70,000, representing defendant's maximum bond.",
             "$100,000, because fault apportionment does not reduce compensatory awards.",
             "$50,000 under equal split.",
             "$0, under pure contributory negligence.",
             "$15,000 after halving 30%.",
             "$30,000 only if defendant acted with criminal malice.",
             "$100,000 minus a flat $70 punitive surcharge.",
             "$10,000 capped by municipal insurance.",
         ], 0,
         "Pure comparative negligence permits a plaintiff even >50% at fault to recover the percentage attributable to defendant (30% of $100,000 = $30,000)."),
        ("BL13", "train",
         "A hiker caught in a sudden blizzard broke into an unoccupied mountain cabin to shelter overnight, eating canned food and burning firewood worth $200, plus damaging the door lock worth $150. Was the hiker privileged, and what must the hiker pay?",
         [
             "Incomplete private necessity: privileged to enter to save life (so owner cannot forcibly eject), yet liable to compensate actual property/food damages ($350).",
             "Completely unprivileged; liable for punitive trespass damages because private necessity never covers food.",
             "Public necessity: completely immune from paying any damages.",
             "Zero privilege and zero damages.",
             "Liable only for nominal $1 trespass damages, not the $350 actual damage.",
             "Privileged only if owner gave prior written permission.",
             "Owner owes hiker rescue fees for maintaining an unlocked cabin.",
             "Liable for treble damages under conversion.",
             "Privilege covers the lock ($150) but doubles food cost.",
             "Strict criminal arson liability for burning firewood.",
         ], 0,
         "Under Vincent v. Lake Erie / Ploof v. Putnam, private necessity privileges entry to protect life/health, but remains an incomplete privilege requiring compensation for actual harm caused."),
        ("BL14", "train",
         "A newspaper negligently published a false report that a private citizen (non-public figure) was arrested for embezzlement, causing actual reputational injury and lost wages. Under Gertz, what fault standard must the private plaintiff prove?",
         [
             "At least negligence regarding falsity (on a matter of public concern, no strict liability; actual malice is required only for presumed/punitive damages, not compensatory actual injury).",
             "Actual malice (knowledge of falsity or reckless disregard) even for proven actual damages.",
             "Zero fault (strict liability) for all punitive damages.",
             "Proof beyond a reasonable doubt.",
             "Intentional infliction of emotional distress by three witnesses.",
             "No falsity needed because truth is no defense.",
             "Actual malice plus loss of a congressional seat.",
             "Only commercial disparagement under UCC 2-313.",
             "Prior criminal conviction of the editor.",
             "Clear and convincing proof of prior restraint.",
         ], 0,
         "Under Gertz v. Robert Welch, states may allow private plaintiffs to recover actual injury on showing at least negligence regarding falsity, reserving actual malice for punitive/presumed damages."),
        # Evidence (6 train + 1 probe)
        ("BL15", "train",
         "Ten seconds after witnessing a truck blow through a red light and hit a cyclist, a shocked bystander gasped to a paramedic, 'That blue truck just ran the red light at 50 miles per hour!' Is the bystander's statement admissible under Federal Rule of Evidence 803(2)?",
         [
             "Yes, as an excited utterance: it relates to a startling event made while the declarant remained under the stress of excitement it caused.",
             "No, because hearsay exceptions apply only if the bystander dies before trial.",
             "No, because statements to paramedics cover only personal medical diagnosis.",
             "Yes, solely as a prior inconsistent statement under Rule 801(d)(1)(A).",
             "No, because 10 seconds allows deliberate fabrication as a matter of law.",
             "Yes, solely if the bystander wrote and notarized a signed affidavit at the intersection.",
             "No, because non-party witnesses can never have excited utterances admitted.",
             "Yes, exclusively under the ancient-documents exception.",
             "No, unless the truck driver explicitly adopted the accusation.",
             "Yes, solely to prove the bystander's good character.",
         ], 0,
         "FRE 803(2) admits statements relating to a startling event made while the declarant is under the stress of excitement, without requiring unavailability."),
        ("BL16", "train",
         "In a civil trial, Defendant calls a witness to testify that Plaintiff was convicted 14 years ago (released from prison 12 years ago) for felony forgery (dishonesty/false statement) to impeach Plaintiff's credibility. No written notice was given before trial, and Plaintiff objects. Under FRE 609(b), what rule applies?",
         [
             "Because over 10 years have passed since conviction AND release, it is admissible only if its probative value substantially outweighs its prejudicial effect AND the proponent gives reasonable written notice.",
             "Any crimen falsi conviction is automatically admissible forever with zero notice or balancing.",
             "All convictions older than 5 years are categorically inadmissible under any circumstances.",
             "It is automatically admitted because civil trials lack FRE 609 protections.",
             "Notice is waived whenever the prior crime involves dishonesty.",
             "Only the plaintiff's own attorney may introduce 14-year-old convictions.",
             "FRE 609 applies exclusively to murder convictions.",
             "It converts into substantive proof of civil breach.",
             "Standard Rule 403 balancing favors admission unless prejudice is extreme.",
             "Only misdemeanors count under FRE 609(b).",
         ], 0,
         "FRE 609(b) overrides automatic crimen falsi admissibility once >10 years have elapsed since conviction/release, imposing a reverse-403 balancing test plus mandatory written notice."),
        ("BL17", "train",
         "An injured plaintiff was wheeled into an ER and told the doctor: 'I have severe chest pain because a falling crate hit me at work—and by the way, my coworker Frank dropped it intentionally.' Which part is admissible under FRE 803(4) (statements for medical diagnosis or treatment)?",
         [
             "Only the chest pain and being struck by a falling crate (pertinent to diagnosis/treatment), NOT the fault attribution ('coworker Frank dropped it intentionally').",
             "Neither part, because ER doctors are not court-appointed experts.",
             "The entire statement including Frank's identity and intent.",
             "Only Frank's identity, because medical records exclude symptoms.",
             "None, unless the plaintiff died in the ER.",
             "Both parts automatically under the business-records rule without foundation.",
             "Only if Frank was present in the emergency room.",
             "Both parts, exclusively in criminal trials.",
             "Neither, because pain symptoms require expert reconstruction.",
             "Only the date of the injury.",
         ], 0,
         "FRE 803(4) admits statements describing medical history, symptoms, and general cause when reasonably pertinent to diagnosis/treatment, normally excluding blame/identity of the tortfeasor."),
        ("BL18", "train",
         "After a bicycle accident, a store added bright reflectors and non-slip tape to its delivery ramp. The injured plaintiff offers evidence of the new tape to prove the ramp was negligently unsafe before the crash. Under FRE 407, is the evidence admissible for that purpose?",
         [
             "No; subsequent remedial measures are inadmissible to prove negligence or culpable conduct, though admissible for limited disputed purposes like feasibility or ownership.",
             "Yes, as direct admission of prior negligence.",
             "No, for all purposes whatsoever including impeachment of a claim that tape was impossible.",
             "Yes, provided the change cost less than $500.",
             "No, solely because ramps are real property fixtures.",
             "Yes, under the present-sense-impression rule.",
             "Yes, whenever a corporate defendant owns multiple stores.",
             "No, unless approved by OSHA within 30 days.",
             "Yes, to prove strict liability in every jurisdiction without exception.",
             "Only in bench trials without a jury.",
         ], 0,
         "FRE 407 bars evidence of subsequent remedial measures to prove negligence, culpable conduct, or defect, permitting admission only if disputed issues like ownership, control, or feasibility arise."),
        ("BL19", "train",
         "Under Crawford v. Washington, when may the prosecution introduce a witness's testimonial hearsay statement against a criminal defendant?",
         [
             "Only if the declarant is unavailable AND the defendant had a prior opportunity for cross-examination.",
             "Whenever the statement fits any traditional common-law excited utterance exception, regardless of cross-examination.",
             "Whenever a police report is authenticated by a clerk.",
             "Whenever the trial judge finds the statement reliable under a totality test.",
             "Only in civil diversity lawsuits.",
             "Whenever the witness moves to a neighboring county.",
             "Always, if corroborated by one fingerprint.",
             "Only during grand jury indictment hearings, never with confrontation.",
             "Whenever a codefendant refuses to plead guilty.",
             "Only if the statement was recorded in writing without an oath.",
         ], 0,
         "Under the Confrontation Clause (Crawford), testimonial hearsay cannot be admitted against a criminal defendant unless the witness is unavailable and the accused had a prior chance to cross-examine."),
        ("BL20", "train",
         "When a party introduces part of a recorded statement at trial, under FRE 106 (Rule of Completeness) the adverse party may require introduction of any other part that:",
         [
             "In fairness ought to be considered at the same time to place the excerpt in proper context.",
             "Contradicts any unrelated witness from an earlier year.",
             "Was created three weeks later by an independent reporter.",
             "Exclusively favors the first party's closing argument.",
             "Replaces live cross-examination entirely.",
             "Deals solely with subsequent liability insurance.",
             "Was protected by attorney-client privilege and never waived.",
             "Contains unrelated hearsay from a bystander.",
             "Must wait until closing rebuttal 5 days later.",
             "Applies solely to sealed real-estate mortgages.",
         ], 0,
         "FRE 106 entitles the adverse party to contemporaneous introduction of omitted portions of a writing or recorded statement that in fairness belong with it for context."),
        # Criminal Law & Procedure (6 train + 1 probe)
        ("BL21", "train",
         "Two co-conspirators agreed to rob a jewelry store. While escaping after the robbery, one co-conspirator—without consulting the other—shot and killed a security guard who blocked the exit, in furtherance of the escape. Is the unarmed co-conspirator guilty of felony murder / co-conspirator murder?",
         [
             "Yes, under both felony murder and Pinkerton co-conspirator liability, because the killing occurred in furtherance of the foreseeable inherently dangerous robbery.",
             "No, because a defendant cannot be guilty of murder without personally pulling the trigger.",
             "No, because escape immediately ends all felony-murder liability the instant they step outside the door.",
             "Only guilty of misdemeanor conspiracy capped at 6 months.",
             "No, because lack of prior consultation always defeats Pinkerton liability.",
             "Guilty of voluntary manslaughter only.",
             "No, unless the unarmed partner provided the bullets.",
             "Guilty strictly under civil conversion, not criminal homicide.",
             "Acquitted because robbery is not an inherently dangerous felony.",
             "Liable solely for accessory after the fact.",
         ], 0,
         "Homicides committed by a co-felon during the res gestae (including immediate flight) of an inherently dangerous felony like robbery impose murder liability under both felony murder and Pinkerton."),
        ("BL22", "train",
         "Defendant entered a locked pharmacy at midnight intending to steal narcotics, picked the safe, and filled a bag, but dropped the bag and fled empty-handed when an alarm sounded. What crime(s) has Defendant completed at common law?",
         [
             "Burglary (completed upon breaking and entering with felonious intent) AND attempted larceny (no asportation completed? Wait: picking up and placing in bag IS asportation -> BOTH burglary AND larceny! Wait inspect phrasing carefully!)",
             "Wait check phrasing", "x", "x", "x", "x", "x", "x", "x", "x"
         ], 0, "tmp"),
    ]
    # Replace BL22 cleanly with crisp non-ambiguous facts (never enters bag -> drops tool outside safe!)
    law_raw[-1] = (
        "BL22", "train",
        "At 2:00 AM, Defendant pried open a locked bakery door intending to steal cash from the register. Just as Defendant stepped across the threshold, a silent alarm flashed and Defendant fled immediately without touching anything inside. Which crime was completed at common law?",
        [
            "Burglary was completed the instant Defendant crossed the threshold with intent to steal, plus attempted larceny.",
            "Neither burglary nor attempt, because Defendant took zero cash.",
            "Completed larceny only, since intent to steal existed.",
            "Robbery, because a silent alarm involves constructive force.",
            "Arson, for damaging the door frame.",
            "Embezzlement, because Defendant lacked lawful possession.",
            "No crime at all under the abandonment defense once Defendant fled empty-handed.",
            "Only civil trespass, because common-law burglary requires daytime entry.",
            "Misappropriation of trade secrets.",
            "Receiving stolen property.",
        ], 0,
        "Common-law burglary completes upon breaking and entering a structure at night with intent to commit a felony inside; abandoning the theft afterward does not undo the completed burglary.")

    law_raw.extend([
        ("BL23", "train",
         "Police arrested Suspect outside an apartment on a valid warrant, placed Suspect in handcuffs inside a locked patrol cruiser, and then searched the interior of Suspect's parked car across the street where Suspect had no access, finding contraband inside a closed backpack. Under Arizona v. Gant, was the vehicle search valid as a search incident to arrest?",
         [
             "No, because Suspect was secured and not within reaching distance of the passenger compartment, AND the warrantless car search was not linked to gathering offense-specific arrest evidence inside the vehicle.",
             "Yes, because Belton allows searching any nearby vehicle after any arrest regardless of securing the suspect.",
             "Yes, solely because the car sat on a public street.",
             "No, only because backpacks inside cars can never be opened even with probable cause.",
             "Yes, under the plain-feel doctrine.",
             "No, unless the car doors were left painted bright red.",
             "Yes, solely because Miranda warnings had not yet been read.",
             "No, only if the suspect owned the car rather than leased it.",
             "Yes, automatically under the border-search exception.",
             "Yes, solely under administrative inventory of a non-impounded car.",
         ], 0,
         "Arizona v. Gant permits search incident to arrest of a vehicle only when the arrestee is unsecured within reaching distance OR it is reasonable to believe evidence of the crime of arrest is inside."),
        ("BL24", "train",
         "During custodial interrogation after receiving Miranda warnings, a suspect stated unambiguously, 'I want a lawyer before answering anything.' Questioning stopped. Two hours later, a different detective re-Mirandized the suspect about an unrelated burglary and obtained a confession. Under Edwards v. Arizona, is the confession admissible in the prosecution's case-in-chief?",
         [
             "No; once the right to counsel is unambiguously invoked under Miranda, police may not reinitiate custodial interrogation on ANY offense without counsel present unless the suspect reinitiates or a 14-day break in custody occurs.",
             "Yes, because switching to a new detective and an unrelated crime always resets Miranda.",
             "Yes, because two hours of rest cures the Edwards bar.",
             "No, only because re-Mirandizing after silence is invalid even for right-to-silence invocations.",
             "Yes, as long as the second confession was completely voluntary.",
             "No, solely under the Sixth Amendment offense-specific Massiah rule.",
             "Yes, unless the suspect filed a written habeas petition.",
             "No, solely because the confession lacked a notary witness.",
             "Yes, provided a parent consented by telephone.",
             "No, only if the crime carried a capital sentence.",
         ], 0,
         "Unlike right to silence (Mosley), invoking Miranda right to counsel under Edwards bars police-initiated interrogation on ANY offense while continuously in custody (and until a 14-day break under Shatzer)."),
        ("BL25", "train",
         "Defendant honestly—though unreasonably—believed a store shelf contained free sample hats and walked out wearing one without paying. Charged with common-law larceny (specific intent), does Defendant's honest unreasonable mistake negate mens rea?",
         [
             "Yes; an honest mistake of fact, even if unreasonable, negates the specific intent to steal required for larceny.",
             "No; only an objectively reasonable mistake of fact can ever negate specific-intent mens rea.",
             "No; mistake of fact applies only to strict-liability regulatory offenses.",
             "Yes, solely if the hat cost under $5.",
             "No, because larceny is a strict-liability crime.",
             "Yes, solely as a complete defense of duress.",
             "No, unless the store clerk verbally agreed.",
             "Only if Defendant also took a receipt.",
             "No; specific intent requires negligence as to non-consent.",
             "Yes, solely under entrapment.",
         ], 0,
         "Because larceny is a specific-intent crime requiring intent to permanently deprive another known not to consent, ANY honest mistake of fact (even unreasonable) negates specific intent."),
        ("BL26", "train",
         "Two acquaintances conspired to counterfeit currency, bought special ink, and leased a press, but police arrested them before a single bill was printed. Under the Wharton Rule or standard federal/MPC conspiracy law, may they be convicted of BOTH conspiracy and attempt?",
         [
             "Common law/federal law does not merge conspiracy into the substantive offense (and here no substantive offense occurred); attempt requires substantial step and conspiracy requires agreement plus overt act, neither triggering Wharton's Rule (which applies only to crimes requiring two participants like adultery).",
             "No, because common-law conspiracy always merges into attempt.",
             "Neither can be convicted of conspiracy until at least one counterfeit bill is sold.",
             "Wharton's Rule bars conspiracy charges for counterfeiting.",
             "Only the landlord who leased the press can be prosecuted.",
             "Buying ink and leasing a press cannot satisfy an overt act.",
             "Conspiracy is invalid because only two people agreed instead of three.",
             "Impossibility bars conspiracy when zero bills exist.",
             "Attempt merges into solicitation automatically.",
             "Both are immune under the exclusionary rule.",
         ], 0,
         "Conspiracy never merges into target offenses or attempts, and buying ink + leasing a press clearly satisfies the overt-act and substantial-step requirements; Wharton's Rule is inapplicable."),
        # Property, CivPro, ConLaw (15 train + 4 probe)
        ("BL27", "train",
         "O conveyed Blackacre to A, who did NOT record. Next, O conveyed Blackacre to B for valuable consideration; B had no notice of A's deed and promptly recorded. Later, A recorded, and then B conveyed to C, who knew about A's deed. In a pure NOTICE recording statute jurisdiction, who owns Blackacre?",
         [
             "C, because under the shelter rule a purchaser from a bona fide purchaser (B) steps into B's protected BFP shoes even if C had notice of A's unrecorded prior deed.",
             "A, because C had actual knowledge of A's earlier deed when C bought from B.",
             "A, because A recorded before C received a deed.",
             "O, because two conflicting deeds cancel title entirely.",
             "B remains owner forever because the shelter rule is void in notice states.",
             "A, unless C paid more than $100,000 in cash.",
             "C only if C was a donee receiving the land by gift without value.",
             "Neither; the property escheats to the county.",
             "A under pure race principles.",
             "B's mortgage lender strictly.",
         ], 0,
         "B took without notice for value in a notice jurisdiction, cutting off A's claim; under the shelter rule, C inherits B's clean BFP title despite C's subsequent knowledge."),
        ("BL28", "train",
         "A jurisdiction has a RACE-NOTICE statute: 'No unrecorded conveyance is valid against a subsequent purchaser for value without notice whose conveyance is first duly recorded.' O conveys to A (doesn't record), then O conveys to B (BFP, no notice, doesn't record yet). A records at 9:00 AM; B records at 11:00 AM. Who prevails?",
         [
             "A, because under a race-notice statute the subsequent BFP (B) wins ONLY by both lacking notice AND recording first.",
             "B, because B lacked notice at the moment of purchase regardless of recording order.",
             "B, because a 2-hour delay on the same morning falls inside an automatic grace period.",
             "A, solely under the doctrine of adverse possession.",
             "O, because neither A nor B recorded at execution.",
             "B under the shelter rule.",
             "A only if A personally notified B at 8:00 AM.",
             "They hold as joint tenants with right of survivorship.",
             "B, because race-notice statutes never penalize late filing.",
             "Title vests in the county recorder.",
         ], 0,
         "Race-notice requires BOTH good faith (no notice) AND winning the race to the recorder's office; since A recorded at 9:00 AM before B's 11:00 AM recording, B loses."),
        ("BL29", "train",
         "Landlord leased an apartment to Tenant for 2 years. Six months later, Tenant transferred the remaining 18 months to Sublessee, retaining zero reversionary interest. Sublessee stopped paying rent. Can Landlord sue Sublessee directly for unpaid rent on privity of estate?",
         [
             "Yes; transferring the entire remaining lease term without retaining a reversion is an ASSIGNMENT (not a sublease), creating privity of estate between Landlord and assignee.",
             "No; labeling or structuring a transfer by Tenant never creates privity of estate with Landlord.",
             "No, because Landlord can sue only the original Tenant in all lease transfers.",
             "Yes, even if Tenant had transferred only 6 of the 18 remaining months.",
             "No, because residential leases are non-assignable by common law.",
             "Only if Sublessee signed a fresh 2-year lease directly with Landlord.",
             "Yes, strictly on privity of contract regardless of whether Assignee assumed covenants.",
             "No, under the Rule Against Perpetuities.",
             "Only for property taxes, never monthly rent.",
             "Yes, solely through constructive eviction.",
         ], 0,
         "Under common-law property rules, transferring 100% of the remaining duration is an assignment establishing privity of estate, making the assignee directly liable for rent covenants."),
        ("BL30", "train",
         "An estate grants 'To Alice for life, then to Bob and his heirs; provided, however, if Bob fails to attend law school by age 30, then to Carol and her heirs.' (Assume Bob is 22 and not yet in law school.) What future interest does Bob hold?",
         [
             "A vested remainder subject to total divestment (because Bob is an ascertained living person with no condition precedent, followed by a shifting condition subsequent).",
             "A contingent remainder.",
             "A possibility of reverter.",
             "An executory interest.",
             "A fee simple absolute.",
             "A right of entry in Alice.",
             "A life estate pur autre vie.",
             "A resulting trust.",
             "A reversion in the grantor.",
             "An easement appurtenant.",
         ], 0,
         "Condition precedes vs divests: 'to Bob and his heirs' creates an immediately vested remainder (no condition precedent), followed by a condition subsequent divesting in favor of Carol's shifting executory interest."),
        ("BL31", "train",
         "Before filing a federal diversity suit, Defendant's sole contact with State X was selling one custom turbine directly in State X to Plaintiff, and Plaintiff's breach-of-warranty claim arose directly from that turbine failing in State X. Under International Shoe and its progeny, does State X have specific personal jurisdiction over Defendant?",
         [
             "Yes; Defendant purposefully availed itself of State X's market and the suit directly arises out of that contact, satisfying specific jurisdiction and fair play.",
             "No; a defendant must maintain permanent offices and general jurisdiction in State X to be sued there.",
             "No; one commercial transaction can never support specific personal jurisdiction.",
             "Yes, as general 'all-purpose' jurisdiction allowing suits for unrelated crashes in Japan.",
             "No, because diversity subject-matter jurisdiction eliminates personal jurisdiction.",
             "Only if Defendant signed an in-state forum-selection waiver.",
             "No, under Erie Railroad v. Tompkins.",
             "Yes, strictly under quasi in rem attachment of Plaintiff's home.",
             "No, unless Defendant earned at least 50% of revenue in State X.",
             "Only in admiralty actions.",
         ], 0,
         "Where a defendant purposefully directs a product sale into the forum and plaintiff's injury arises directly out of that transaction, specific personal jurisdiction attaches under International Shoe."),
        ("BL32", "train",
         "A federal court sitting in diversity must decide whether a state statute of limitations (already expired under state law) or Federal Rule of Civil Procedure 3 (commencement on filing) governs when a complaint was filed before expiration but served after expiration. Under Walker v. Armco Steel (applying Erie/Hanna), what controls?",
         [
             "State law controls, because FRCP 3 merely sets timing for federal steps and does not squarely displace state tolling/service rules for state statutes of limitations.",
             "FRCP 3 automatically overrides every state limitation/service rule under the Supremacy Clause.",
             "Federal common law creates a uniform 4-year grace period.",
             "The court flips a coin when outcome-determinative.",
             "FRCP 3 controls solely if the claim exceeds $150,000.",
             "State law controls only in federal-question cases, never in diversity.",
             "The plaintiff elects whichever rule is longer.",
             "Summary judgment is granted without applying any limitation law.",
             "Both rules apply cumulatively requiring double filing.",
             "Appellate courts decide de novo without state precedent.",
         ], 0,
         "Under Walker v. Armco Steel, FRCP 3 is not broad enough to collide with state service-of-process tolling requirements; therefore Erie/Hanna requires applying state statute-of-limitations law."),
        ("BL33", "train",
         "Plaintiff sued Driver for $40,000 in negligence for car damage and won a final judgment on the merits. One year later, Plaintiff sues Driver in a second action seeking $60,000 for back injuries sustained in the EXACT same crash. Under standard transactional claim preclusion (res judicata), what happens?",
         [
             "The second suit is barred by claim preclusion, because all claims for relief arising out of the same transaction or occurrence (the single collision) must be brought together.",
             "The second suit proceeds, because personal injuries and property damage are always separate causes of action under federal/modern transactional rules.",
             "Issue preclusion bars only damages above $40,000.",
             "Driver is estopped from raising claim preclusion after losing the first trial.",
             "The second suit proceeds automatically as a permissive crossclaim.",
             "Double recovery is permitted for medical bills.",
             "Only offensive non-mutual collateral estoppel applies.",
             "The court consolidates the closed judgment retroactively into equity.",
             "Claim preclusion applies solely when Plaintiff lost the first suit.",
             "Res judicata never applies to tort actions.",
         ], 0,
         "Under the modern transactional test (Restatement Second of Judgments), a single collision is one transaction/occurrence, so splitting property and bodily-injury claims merges and bars the second suit."),
        ("BL34", "train",
         "A state law prohibits all out-of-state dairy companies from selling milk inside the state unless the home state grants reciprocal privileges, while permitting in-state dairies unrestricted sales, purely to shelter local farmers from price competition. Under Dormant Commerce Clause doctrine, how does a court analyze this statute?",
         [
             "Strictest ('virtually per se invalid') scrutiny: a facially discriminatory protectionist law falls unless the state shows an important non-economic local interest with NO non-discriminatory alternatives.",
             "Mere rational basis review, upholding the statute if any hypothetical farmer benefits.",
             "Intermediate scrutiny equal to time, place, and manner speech rules.",
             "Permissible because states hold plenary police power over food pricing.",
             "Exempt from Dormant Commerce Clause review under the market-participant exception.",
             "Upheld automatically whenever passed by public ballot referendum.",
             "Only invalid if Congress enacted a conflicting tax rate.",
             "Evaluated under the Privileges and Immunities Clause for corporations.",
             "Upheld unless the state buys milk itself as a market regulator.",
             "Void solely under the Third Amendment.",
         ], 0,
         "Facial economic protectionism discriminating against out-of-state commerce triggers strict Dormant Commerce Clause scrutiny (virtually per se invalid) and fails absent a non-protectionist necessity with no less-discriminatory alternative."),
        ("BL35", "train",
         "A city ordinance bans all billboards within downtown strictly EXCEPT billboards displaying political campaign slogans or local civic events, regardless of safety size. Under Reed v. Town of Gilbert, what First Amendment standard applies?",
         [
             "Strict scrutiny, because distinguishing speech on its face by subject matter or topic ('political' vs commercial/other topics) is content-based.",
             "Content-neutral intermediate scrutiny, because the ban aims at traffic aesthetics.",
             "Rational basis review, because billboards are a form of visual nuisance.",
             "Public-forum non-review.",
             "Overbreadth automatically allows selective political exemptions without scrutiny.",
             "Permissible under prior-restraint time, place, and manner alone.",
             "Valid only if local merchants pay an advertising fee.",
             "Evaluated under the Takings Clause.",
             "Subject only to dormant preemption.",
             "Content-neutral provided the city holds no partisan animus.",
         ], 0,
         "Under Reed v. Town of Gilbert, a regulation defining exemptions by communicative content/subject matter on its face is content-based and triggers strict scrutiny regardless of benign legislative motive."),
        ("BL36", "train",
         "A public state university fires a tenured biology professor without any prior notice or pre-termination chance to respond, claiming budget cuts require immediate removal. Under Cleveland Board of Education v. Loudermill, what procedural due process right applies?",
         [
             "Because a tenured public professor holds a property interest in continued employment, due process requires at least pre-termination notice and an opportunity to respond plus a post-termination hearing.",
             "Zero hearing is required because public university employment is always purely at-will.",
             "Only a post-termination letter 6 months later suffices without notice.",
             "A full jury trial before any administrative suspension.",
             "Substantive due process bans all public university budget layoffs forever.",
             "Equal protection rational basis eliminates procedural rights.",
             "Private employment contract rules preempt constitutional due process.",
             "Only students enjoy Fourteenth Amendment property interests.",
             "The professor must post a $50,000 administrative bond before speaking.",
             "Due process applies exclusively to criminal fines, not public jobs.",
         ], 0,
         "Public employees removable only 'for cause' hold a Fourteenth Amendment property interest entitling them under Loudermill to pre-termination notice, explanation of evidence, and an opportunity to respond."),
        ("BL37", "train",
         "Under federal Equal Protection doctrine, a state statute granting tuition discounts solely to children of long-term state residents while denying them to new residents who moved in within 6 months impairs which right and triggers what scrutiny?",
         [
             "It burdens the fundamental right to interstate travel/migration and triggers strict scrutiny.",
             "Rational basis, because tuition discounts are economic benefits.",
             "Intermediate scrutiny reserved for gender classifications.",
             "Unreviewable under the Eleventh Amendment.",
             "Permissible automatically under the Tenth Amendment.",
             "Valid if the residency cutoff is shorter than 5 years.",
             "Applies only to non-citizens under Article IV.",
             "Tested solely for procedural notice.",
             "Subject to Dormant Commerce Clause market-participant immunity.",
             "Permissible whenever state revenue drops 5%.",
         ], 0,
         "Durational residency requirements penalizing recent interstate migrants (Shapiro v. Thompson / Saenz v. Roe) burden the fundamental right to travel and face strict scrutiny."),
        ("BL38", "train",
         "A landowner paved a driveway across a neighbor's vacant corner lot in plain view, without permission, continuously and exclusively for the full 15-year statutory period. Notice: the owner believed the strip was hers by mistake. What type of easement or title can she claim if she only drove across it twice weekly rather than fencing or possessing exclusively?",
         [
             "An easement by prescription, because continuous (per ordinary seasonal/weekly use), open/notorious, and adverse use without exclusivity suffices for a prescriptive easement (unlike adverse possession of fee title).",
             "Fee simple title by adverse possession even without exclusive possession.",
             "Neither, because believing the strip was hers negates hostility in all jurisdictions.",
             "An easement by necessity despite having direct street frontage.",
             "A revocable oral license that vests permanently.",
             "An irrevocable easement by implication from prior division.",
             "Only a profit a prendre for timber removal.",
             "Zero rights, because driving twice weekly is never 'continuous.'",
             "Eminent domain compensation from the county.",
             "A negative easement for light and air.",
         ], 0,
         "Prescriptive easements require open, notorious, adverse, and continuous use (matching ordinary easement use, not continuous 24/7 occupation or exclusivity); mistake still counts as adverse in majority jurisdictions."),
        ("BL39", "train",
         "In federal court, Plaintiff timely sues Defendant A before the statute of limitations expires. After the statute runs, Plaintiff amends the complaint to add Defendant B (the parent company). Under FRCP 15(c)(1)(C), when does the amendment naming B 'relate back' to the original filing date?",
         [
             "When it arises from the same conduct/transaction, B received timely notice within the Rule 4(m) service period (no prejudice), AND B knew or should have known the action would have been brought against B but for a mistake concerning the proper party's identity.",
             "Never; adding a new defendant after expiration is always strictly barred.",
             "Whenever the claim shares one common witness, even without timely notice to B.",
             "Automatically under FRCP 15(a) without checking notice or mistake.",
             "Only if Plaintiff proves intentional fraud by Defendant B.",
             "Only if Defendant A stipulates to dismiss itself first.",
             "Whenever B's CEO happened to read about the crash in a newspaper 3 years later.",
             "Under diversity law, FRCP 15(c) can never apply even when state relation-back is broader.",
             "Only in admiralty cases.",
             "Whenever damages exceed $500,000.",
         ], 0,
         "Krupski v. Costa Crociere & FRCP 15(c)(1)(C) permit relation back against a new party if same transaction, notice within Rule 4(m) window without prejudice, and defendant knew of Plaintiff's identity mistake."),
        ("BL40", "train",
         "An appeals court reviews a trial judge's decision to exclude a late-disclosed expert witness due to discovery violations AND a summary judgment legal ruling. What respective standards of review apply?",
         [
             "Abuse of discretion for the discovery/evidentiary sanction; de novo for summary judgment.",
             "De novo for both rulings.",
             "Clear error for summary judgment; de novo for discovery sanctions.",
             "Abuse of discretion for both rulings.",
             "Substantial evidence for summary judgment; strict scrutiny for discovery.",
             "Harmless error automatically vacates discovery exclusions without discretion.",
             "Arbitrary-and-capricious only on constitutional issues.",
             "Summary judgment is unappealable even when final.",
             "Clear error for legal interpretations of statutes; de novo for witness credibility.",
             "Jury verdict standard for both.",
         ], 0,
         "Appellate courts review summary judgment rulings (pure questions of law) de novo, while reviewing trial management, evidentiary rulings, and discovery sanctions for abuse of discretion."),
        ("BL41", "train",
         "A testator validly executed a typed, witnessed will in 2020 leaving her estate to Nephew. In 2023, intending to revoke, she tore only the signature corner slightly while leaving the text intact, saying 'Wait—I changed my mind, I won't tear it,' and placed it back in her safe. Is the 2020 will revoked?",
         [
             "No; revocation by physical act requires BOTH a destructive act AND simultaneous intent to revoke—abandoning the act mid-tearing means neither was completed.",
             "Yes; tearing even one millimeter of a will page irrevocably voids the will automatically.",
             "Yes; spoken intent later revokes written wills even without destruction.",
             "No, solely because wills cannot be revoked by physical acts after 2020.",
             "Yes, under dependent relative revocation.",
             "Revoked 50%, leaving half to Nephew.",
             "Invalid unless re-executed before 3 witnesses immediately.",
             "Automatically revokes only residuary personal property.",
             "Esheets to the state probate bar.",
             "Converted into an oral nuncupative will.",
         ], 0,
         "Physical revocation requires both an effective physical act AND concurrent revocation intent; stopping before completing the act upon changing mind preserves the valid will."),
        # 7 Law Probes
        ("PL01", "probe",
         "Seller mailed a signed contract offer to Buyer for custom machinery ($10,000), valid until June 10. On June 4, Buyer dispatched a letter rejecting the offer. On June 5, Buyer changed his mind and emailed an acceptance, which reached Seller's inbox at 9:00 AM on June 5—two hours BEFORE the mailed rejection arrived at 11:00 AM. Does a binding contract exist?",
         [
             "Yes; when an offeree sends a rejection first and then dispatches a faster acceptance that arrives BEFORE the rejection, the earlier-received acceptance forms a contract.",
             "No; under the mailbox rule, a mailed rejection takes effect strictly upon dispatch and forever kills the power of acceptance.",
             "No; emails are incapable of forming acceptance after a postal rejection was mailed.",
             "Yes, solely because the mailbox rule guarantees every acceptance wins regardless of arrival order.",
             "No, unless the offer explicitly invited email as the exclusive medium.",
             "Yes, under the main-purpose exception.",
             "No, because $10,000 sales forbid electronic acceptance under UCC 2-201.",
             "No; contradictory communications cancel both and convert into an option.",
             "Yes, solely through promissory estoppel.",
             "No, because custom machinery is a non-UCC service.",
         ], 0,
         "Under Restatement (Second) §40, a rejection takes effect on receipt; if an offeree dispatches a rejection first and a faster acceptance arrives BEFORE the rejection, the acceptance reaches the offeror first and binds."),
        ("PL02", "probe",
         "During a city festival, a pedestrian climbed onto a decorative scaffolding ledge clearly marked 'Authorized Crew Only' and fell when a poorly welded bolt gave way. Notice: the city failed to post an officer nearby. In a common-law jurisdiction retaining traditional entrant status rules, what duty did the city owe this undiscovered trespasser regarding artificial conditions?",
         [
             "No duty to make safe or warn of hidden defects for an undiscovered trespasser—only a duty to refrain from willful, wanton, or intentional harm.",
             "The highest duty of affirmative inspection owed to business invitees.",
             "Reasonable care to inspect and repair every bolt for trespassers.",
             "Strict liability for scaffold heights over 3 feet.",
             "Res ipsa loquitur imposes automatic comparative negligence.",
             "Duty to post bilingual audio alerts 24/7.",
             "Complete immunity even for booby traps and intentional shooting.",
             "Negligence per se from every maintenance delay.",
             "Attractive nuisance automatically covers adult climbers.",
             "Indemnification from the festival vendor.",
         ], 0,
         "Under traditional premises-liability tiers, a landowner owes an undiscovered (unanticipated) trespasser no duty of reasonable care or inspection—only to refrain from willful/wanton misconduct."),
        ("PL03", "probe",
         "On cross-examination, Prosecutor asks Witness: 'Isn't it true you lied on your mortgage application two years ago to obtain a loan?' Witness denies it. Prosecutor now offers a bank manager's testimony and the signed mortgage form solely to prove Witness lied on the application. Under FRE 608(b), is that extrinsic evidence admissible?",
         [
             "No; while specific bad acts bearing on untruthfulness may be asked on cross-examination, extrinsic evidence is strictly barred to prove character-for-untruthfulness acts (unlike criminal convictions under FRE 609).",
             "Yes; once a witness denies an uncharged prior lie, extrinsic proof is always admissible.",
             "No, because prior mortgage lies cannot even be asked about on cross-examination.",
             "Yes, as a business record under FRE 803(6) automatically overriding 608(b).",
             "Yes, provided the mortgage exceeded $50,000.",
             "No, solely because cross-examination must stick strictly to felony convictions.",
             "Yes, under the Rule of Completeness.",
             "Yes, if the bank manager is an expert.",
             "No, unless the crime was committed against the same defendant.",
             "Yes, exclusively in civil cases.",
         ], 0,
         "FRE 608(b) allows cross-examination into specific instances of untruthfulness in the court's discretion, but strictly forbids extrinsic evidence to prove those acts—the examiner must take the witness's answer."),
        ("PL04", "probe",
         "Police set up a highway sobriety checkpoint stopping EVERY fourth car briefly for 30 seconds under fixed non-discretionary departmental guidelines to check drivers for visible intoxication. Does this suspicionless stop violate the Fourth Amendment?",
         [
             "No; brief, standardized highway sobriety checkpoints serving immediate roadway safety interests with minimal intrusion and zero officer discretion are constitutional under Michigan Dept. of State Police v. Sitz.",
             "Yes; every vehicle stop under any circumstances requires individualized reasonable suspicion.",
             "No, provided police also search every trunk for narcotics without a warrant.",
             "Yes, unless police hold a pre-signed warrant for each license plate.",
             "Yes, under Edmond because sobriety checkpoints seek general crime control.",
             "No, solely if drivers consent in writing beforehand.",
             "Yes, under Miranda v. Arizona.",
             "No, only on federal interstate highways and never state roads.",
             "Yes, unless 100% of stopped drivers are arrested.",
             "Invalid under the Takings Clause.",
         ], 0,
         "Michigan v. Sitz upheld standardized, neutral sobriety checkpoints (stopping cars on fixed formula rather than officer whim) given the vital interest in highway safety against drunk driving and minimal intrusion."),
        ("PL05", "probe",
         "Donor validly executed and recorded a deed granting Whiteacre 'to Church so long as the property is used for religious worship.' Five years later, Church converted the building into a commercial cafe. What interest does Donor hold automatically upon conversion?",
         [
             "Possibility of reverter, which automatically reverts fee simple absolute title back to Donor the instant the determinable condition ceases (Whiteacre was a fee simple determinable).",
             "Right of entry (power of termination), leaving title in Church unless Donor re-enters or sues.",
             "Nothing; temporal durational conditions on land are void restraints on alienation.",
             "A shifting executory interest held by the city.",
             "A life estate pur autre vie.",
             "A vested remainder subject to open.",
             "An easement in gross.",
             "Only an equitable lien for cafe revenue.",
             "Adverse possession starts immediately against Donor without condition.",
             "A fee tail male.",
         ], 0,
         "'So long as' creates a fee simple determinable paired with a possibility of reverter in the grantor, automatically reverting ownership when worship ends (unlike 'provided that', which triggers a right of entry)."),
        ("PL06", "probe",
         "Two state-court litigants completed a full jury trial deciding whether Widget Corp negligently designed a brake valve; the jury explicitly found 'Valve Not Defective.' Months later, a DIFFERENT plaintiff injured by the SAME model valve sues Widget Corp in federal court and moves for NON-MUTUAL OFFENSIVE issue preclusion? Wait check direction: here Widget WON 'Not Defective', can Widget Corp invoke DEFENSIVE non-mutual issue preclusion against the SECOND plaintiff who was NOT a party to the first suit?!",
         "x", "x", "x", "x", "x", "x", "x", "x", "x", 0, "x")
    ])
    # Fix PL06 cleanly! Due process forbids binding a non-party to an adverse judgment!
    law_raw[-1] = (
        "PL06", "probe",
         "In Lawsuit 1, Passenger A sued Transit Corp over a bus derailment, and the jury explicitly found 'Transit Corp Was NOT Negligent.' Later, Passenger B (injured on the same bus, not a party or in privity with A) sues Transit Corp. May Transit Corp use NON-MUTUAL DEFENSIVE issue preclusion to bind Passenger B to the first jury's finding?",
         [
             "No; Fifth/Fourteenth Amendment Due Process forbids binding a new litigant who never had a full and fair day in court as a party or privy.",
             "Yes; non-mutual defensive collateral estoppel binds every future bystander automatically.",
             "Yes, provided Transit Corp won by a unanimous 12-0 jury verdict.",
             "No, solely because negligence is never subject to issue preclusion.",
             "Yes, under the Rooker-Feldman doctrine.",
             "Yes, if Passenger B testified for 5 minutes as a non-party witness.",
             "No, solely because federal courts ignore state jury verdicts.",
             "Yes, unless damages exceed $75,000.",
             "No, under the Erie doctrine alone.",
             "Yes, under FRCP 15(c) relation back.",
         ], 0,
         "Under Blonder-Tongue and Constitutional Due Process, issue preclusion can ONLY be asserted AGAINST someone who was a party (or in privity) in the first action; Passenger B cannot be bound without her own day in court.")

    law_raw.append((
        "PL07", "probe",
         "Congress passed a federal statute imposing an explicit tax on carbon emissions, paired with detailed reporting, leaving states completely free to set local zoning. A challenger argues Congress lacks authority under Article I because environmental regulation is traditionally a state domain. Under NFIB v. Sebelius and the Taxing Power, how is the statute evaluated?",
         [
             "Upheld under Congress's broad Article I Taxing Power so long as it raises some revenue and operates functionally as a tax rather than a punitive prohibition.",
             "Struck down automatically unless supported independently by the Commerce Clause.",
             "Invalid under the Tenth Amendment because carbon triggers local zoning.",
             "Permissible solely under the Treaty Power.",
             "Struck down under strict First Amendment scrutiny.",
             "Unconstitutional unless 38 states ratify a constitutional amendment.",
             "Valid only on federal post offices.",
             "Struck down under Dormant Commerce Clause protectionism.",
             "Requires presidential line-item veto.",
             "Invalid under the Twenty-First Amendment.",
         ], 0,
         "Under Article I §8 and NFIB v. Sebelius, a measure that generates revenue and lacks punitive scienter/prohibition features is valid under the Taxing Power even where the Commerce Clause would not reach."))

    assert len(law_raw) == 48, f"Expected 48 law items, got {len(law_raw)}"
    train_law = [shuffle_mcq(k, "law", q, opts, ci, ana) for (k, sp, q, opts, ci, ana) in law_raw if sp == "train"]
    probe_law = [shuffle_mcq(k, "law", q, opts, ci, ana) for (k, sp, q, opts, ci, ana) in law_raw if sp == "probe"]
    assert len(train_law) == 41 and len(probe_law) == 7
    return train_law, probe_law, shots


def build_biz_items() -> tuple[list[dict], list[dict], list[dict]]:
    """Return (train_32, probe_5, biz_shots_4) — all quantitative answers computed in Python."""
    def q_item(key, split, question, true_val, fmt_fn, wrong_vals, analysis):
        opts = [fmt_fn(true_val)] + [fmt_fn(w) for w in wrong_vals]
        assert len(opts) == 10 and len(set(opts)) == 10, f"Collision in {key}: {opts}"
        return (split, shuffle_mcq(key, "business", question, opts, 0, analysis))

    # 4 disjoint Business shots (2 train, 2 probe)
    shots = [
        q_item("BS_TR1", "shot",
               "An investor deposits $5,000 at 6% annual interest compounded yearly for 3 years. What is the ending balance?",
               5000 * (1.06**3), lambda v: f"${v:,.2f}",
               [5000 + 3 * 300, 5000 * 1.19, 5000 * (1.05**3), 5000 * (1.06**2), 5000 * (1.06**4), 5600.0, 5810.0, 6100.0, 5985.5],
               "Ending balance = 5000 * (1.06)^3 = 5000 * 1.191016 = $5,955.08.")[1],
        q_item("BS_TR2", "shot",
               "A bond with $1,000 face value pays an annual $70 coupon and currently trades at $940. What is its current yield?",
               70 / 940 * 100, lambda v: f"{v:.2f}%",
               [7.00, 6.58, 7.12, 7.65, 8.10, 6.40, 8.50, 7.80, 5.95],
               "Current yield = Annual Coupon / Market Price = 70 / 940 = 7.45%.")[1],
        q_item("BS_PR1", "shot",
               "A manufacturer sells a device at $50 with $32 unit variable cost and $61,200 fixed overhead. What is the break-even quantity?",
               61200 / (50 - 32), lambda v: f"{int(round(v)):,} devices",
               [1750, 2150, 2650, 3150, 3850, 4150, 4650, 5150, 2450],
               "Contribution margin = $50 - $32 = $18/device. Break-even = 61,200 / 18 = 3,400 devices.")[1],
        q_item("BS_PR2", "shot",
               "A firm has $120,000 in current assets, $30,000 in inventory, and $60,000 in current liabilities. What is its quick (acid-test) ratio?",
               (120000 - 30000) / 60000, lambda v: f"{v:.2f}",
               [2.00, 0.50, 1.00, 1.25, 1.75, 2.25, 2.50, 0.75, 1.80],
               "Quick ratio = (Current Assets - Inventory) / Current Liabilities = (120,000 - 30,000) / 60,000 = 1.50.")[1],
    ]

    biz_all = []
    # 1. WACC with tax shield
    wacc1 = (60 / 100) * 11.0 + (40 / 100) * 6.0 * (1 - 0.25)
    biz_all.append(q_item("BB01", "train",
        "A firm is financed 60% by equity (cost 11.0%) and 40% by debt (pre-tax cost 6.0%). If the corporate tax rate is 25%, what is the firm's after-tax WACC?",
        wacc1, lambda v: f"{v:.2f}%",
        [9.00, 8.10, 7.50, 9.60, 8.70, 7.80, 10.20, 6.90, 9.30],
        f"After-tax cost of debt = 6.0% * (1 - 0.25) = 4.5%. WACC = 0.60(11.0%) + 0.40(4.5%) = 6.60% + 1.80% = {wacc1:.2f}%."))

    # 2. CAPM cost of equity
    capm2 = 3.5 + 1.4 * (9.5 - 3.5)
    biz_all.append(q_item("BB02", "train",
        "Under CAPM, the risk-free rate is 3.5%, expected market return is 9.5%, and a stock has beta 1.4. What is the stock's required return?",
        capm2, lambda v: f"{v:.2f}%",
        [16.80, 13.30, 8.40, 11.40, 12.60, 10.90, 9.90, 14.50, 15.10],
        f"E(R) = Rf + beta*(Rm - Rf) = 3.5% + 1.4*(9.5% - 3.5%) = 3.5% + 8.4% = {capm2:.2f}%."))

    # 3. Bond price exact (2-year, 6% annual coupon, 8% yield, $1,000 face -> exact $964.33!)
    bp3 = 60 / 1.08 + 1060 / (1.08**2)
    biz_all.append(q_item("BB03", "train",
        "A 2-year $1,000 par bond pays a 6% annual coupon (next coupon in 1 year). If market yield to maturity is 8%, what is the bond's fair price?",
        bp3, lambda v: f"${v:,.2f}",
        [960.00, 962.10, 963.91, 966.50, 970.40, 981.48, 1000.00, 1036.67, 945.20],
        f"PV = 60/1.08 + 1060/1.08^2 = 55.5556 + 1060/1.1664 = 55.5556 + 908.7791 = ${bp3:,.2f}."))

    # 4. Modified duration of 3-yr zero-coupon bond at 5% yield: ModDur = MacDur / (1+y) = 3 / 1.05
    md4 = 3 / 1.05
    biz_all.append(q_item("BB04", "train",
        "A 3-year zero-coupon bond is priced to yield 5% annually (compounded once per year). What is its modified duration in years?",
        md4, lambda v: f"{v:.3f}",
        [3.000, 2.950, 3.150, 2.750, 2.600, 2.500, 1.500, 2.900, 2.450],
        f"A zero-coupon bond's Macaulay duration equals maturity (3.000 yrs). Modified duration = 3 / (1 + 0.05) = {md4:.3f}."))

    # 5. Binomial 1-step European call option pricing (risk-neutral!)
    # S0=50, u=1.2 (60), d=0.8 (40), K=52, r=5% per step -> p_rn = (1.05 - 0.8)/(1.2 - 0.8) = 0.25/0.40 = 0.625. Cu = max(0,60-52)=8, Cd=0 -> C0 = 0.625*8 / 1.05 = 5 / 1.05
    c0_5 = (0.625 * 8) / 1.05
    biz_all.append(q_item("BB05", "train",
        "A non-dividend stock currently trades at $50. In one step, it rises to $60 or falls to $40, and the one-period risk-free rate is 5%. What is the no-arbitrage price of a one-step European call option with strike $52?",
        c0_5, lambda v: f"${v:.2f}",
        [4.00, 5.00, 3.81, 4.35, 5.25, 6.10, 2.86, 7.62, 5.50],
        f"Risk-neutral probability p = (1.05*50 - 40)/(60 - 40) = (52.5 - 40)/20 = 0.625. Call payoff is $8 up, $0 down. Call price = (0.625 * 8)/1.05 = 5/1.05 = ${c0_5:.2f}."))

    # 6. NPV of 3-year project at 10% discount rate
    npv6 = -10000 + 4400 / 1.1 + 4840 / (1.1**2) + 6655 / (1.1**3)
    # exact integers: 4000 + 4000 + 5000 - 10000 = 3000!
    biz_all.append(q_item("BB06", "train",
        "A project costs $10,000 today and yields cash inflows of $4,400 at Year 1, $4,840 at Year 2, and $6,655 at Year 3. At a 10% discount rate, what is the project's NPV?",
        npv6, lambda v: f"${v:,.0f}",
        [2450, 2750, 3250, 3500, 4000, 5895, 1850, 2100, 4400],
        f"Discounted cash flows: 4400/1.1 = 4000; 4840/1.21 = 4000; 6655/1.331 = 5000. Total PV = $13,000, minus $10,000 cost = ${npv6:,.0f}."))

    # 7. Gordon Growth Stock Valuation: D0 = 2.40, g = 5%, r = 11% -> D1 = 2.40*1.05 = 2.52 -> P0 = 2.52/0.06 = $42.00
    p0_7 = 2.40 * 1.05 / (0.11 - 0.05)
    biz_all.append(q_item("BB07", "train",
        "A firm just paid an annual dividend of $2.40 per share (D0). Dividends grow permanently at 5% per year, and investors require an 11% return. Under the Gordon growth model, what is the intrinsic share price?",
        p0_7, lambda v: f"${v:.2f}",
        [40.00, 21.82, 22.91, 44.10, 48.00, 36.00, 38.40, 24.00, 50.40],
        f"Next dividend D1 = D0*(1+g) = 2.40 * 1.05 = $2.52. P0 = D1/(r - g) = 2.52/(0.11 - 0.05) = ${p0_7:.2f}."))

    # 8. LIFO vs FIFO Ending Inventory / COGS
    # Beg inv: 100 @ $10; Buy 200 @ $13; Sell 220 units. Under FIFO, COGS = 100*10 + 120*13 = 1000+1560 = 2560; LIFO COGS = 200*13 + 20*10 = 2800
    cogs_fifo8 = 100 * 10 + 120 * 13
    biz_all.append(q_item("BB08", "train",
        "A store began with 100 units costing $10 each, purchased 200 units at $13 each, and sold 220 units. Under periodic FIFO, what is Cost of Goods Sold (COGS)?",
        cogs_fifo8, lambda v: f"${v:,}",
        [2800, 2860, 2200, 2640, 2400, 1040, 800, 2720, 2480],
        f"Periodic FIFO sells oldest layers first: 100 * $10 + 120 * $13 = $1,000 + $1,560 = ${cogs_fifo8:,}."))

    # 9. LIFO Ending Inventory
    ei_lifo9 = 80 * 10
    biz_all.append(q_item("BB09", "train",
        "Using the same inventory layers (100 beginning units @ $10, 200 purchased @ $13, 220 units sold), what is Ending Inventory under periodic LIFO?",
        ei_lifo9, lambda v: f"${v:,}",
        [1040, 960, 2800, 2560, 880, 1200, 720, 1120, 640],
        f"Remaining units = 300 - 220 = 80. Under periodic LIFO, newest units (all 200 @ $13 + 20 @ $10) are sold first, leaving 80 beginning units @ $10 = ${ei_lifo9:,}."))

    # 10. Double-declining balance depreciation Year 2
    # Cost $50,000, Salvage $5,000, Useful life 5 yrs -> DDB rate = 2/5 = 40% applied to NBV (ignoring salvage until reaching it): Y1 dep = 50000*0.4=20000 (NBV=30000); Y2 dep = 30000*0.4=12000!
    dep2_10 = 50000 * 0.6 * 0.4
    biz_all.append(q_item("BB10", "train",
        "A machine costing $50,000 has a 5-year useful life and $5,000 salvage value. Using Double-Declining-Balance (DDB) depreciation, what is Year 2 depreciation expense?",
        dep2_10, lambda v: f"${v:,.0f}",
        [10800, 9000, 20000, 18000, 15000, 14400, 7200, 8000, 16000],
        f"DDB rate = 2/5 = 40% on Beginning Book Value (salvage is NOT subtracted upfront). Year 1 dep = 40% * 50,000 = $20,000 -> Year 2 BBV = $30,000 -> Year 2 dep = 40% * 30,000 = ${dep2_10:,.0f}."))

    # 11. Deferred Tax Liability (DTL): Tax dep exceeds book dep by $40,000, tax rate = 30% -> DTL = 40,000 * 0.30 = $12,000
    biz_all.append(q_item("BB11", "train",
        "A firm reports accounting book value of equipment at $200,000 and tax basis at $160,000 due to accelerated tax depreciation. At a 30% corporate tax rate, what Deferred Tax Liability (DTL) is created?",
        12000, lambda v: f"${v:,}",
        [40000, 48000, 60000, 8000, 16000, 24000, 10000, 14000, 4000],
        "Temporary taxable difference = Carrying Amount - Tax Basis = $200,000 - $160,000 = $40,000. DTL = $40,000 * 30% = $12,000."))

    # 12. EOQ Economic Order Quantity: D = 14,400 units/yr, S = $50/order, H = $4/unit/yr -> sqrt(2*14400*50 / 4) = sqrt(360000) = 600
    eoq12 = math.sqrt(2 * 14400 * 50 / 4)
    biz_all.append(q_item("BB12", "train",
        "Annual demand is 14,400 units, ordering cost is $50 per order, and annual holding cost is $4 per unit. What is the Economic Order Quantity (EOQ)?",
        eoq12, lambda v: f"{int(round(v)):,} units",
        [300, 424, 500, 720, 850, 900, 1200, 450, 360],
        f"EOQ = sqrt(2*D*S/H) = sqrt(2 * 14,400 * 50 / 4) = sqrt(360,000) = {int(eoq12)} units."))

    # 13. DuPont ROE: Net Profit Margin 8%, Asset Turnover 1.5x, Equity Multiplier 2.0x -> ROE = 0.08 * 1.5 * 2.0 = 24%
    roe13 = 8.0 * 1.5 * 2.0
    biz_all.append(q_item("BB13", "train",
        "A retailer has a net profit margin of 8%, asset turnover of 1.5, and an equity multiplier (Assets/Equity) of 2.0. By DuPont analysis, what is Return on Equity (ROE)?",
        roe13, lambda v: f"{v:.1f}%",
        [12.0, 16.0, 18.0, 20.0, 22.5, 26.0, 28.0, 30.0, 11.5],
        f"DuPont ROE = Net Margin * Asset Turnover * Equity Multiplier = 8% * 1.5 * 2.0 = {roe13:.1f}%."))

    # 14. Monopoly profit maximization: P = 100 - 2Q, MC = 20 -> MR = 100 - 4Q = 20 -> Q = 20, P = 60 -> profit = (60-20)*20 = 800
    biz_all.append(q_item("BB14", "train",
        "A monopolist faces inverse demand P = 100 - 2Q with constant marginal cost MC = $20 and zero fixed cost. What is its profit-maximizing output quantity Q?",
        20, lambda v: f"{v} units",
        [10, 15, 25, 30, 35, 40, 45, 50, 12],
        "MR = 100 - 4Q (twice the demand slope). Set MR = MC: 100 - 4Q = 20 => 4Q = 80 => Q = 20 units."))

    # 15. Operating leverage DOL = Contribution Margin / EBIT -> Sales $500k, VC $300k -> CM=$200k, FC=$120k -> EBIT=$80k -> DOL = 200/80 = 2.50
    dol15 = 200 / 80
    biz_all.append(q_item("BB15", "train",
        "A plant generates $500,000 in sales, $300,000 in variable costs, and $120,000 in fixed operating costs. What is its Degree of Operating Leverage (DOL)?",
        dol15, lambda v: f"{v:.2f}",
        [1.60, 1.85, 2.00, 2.25, 2.75, 3.00, 4.17, 6.25, 1.50],
        f"Contribution Margin = 500k - 300k = $200k; EBIT = 200k - 120k = $80k. DOL = CM / EBIT = 200 / 80 = {dol15:.2f}."))

    # 16. Variance reduction / 2-asset portfolio std dev: w1=0.5, sig1=20%, w2=0.5, sig2=12%, rho=0 -> sqrt(0.25*400 + 0.25*144) = sqrt(100+36)=sqrt(136)=11.66%
    # Make exact Pythagorean! w1=0.5, sig1=16%, w2=0.5, sig2=12%, rho=0 -> sqrt(64+36) = sqrt(100) = 10.0%!
    sigp16 = math.sqrt((0.5 * 16)**2 + (0.5 * 12)**2)
    biz_all.append(q_item("BB16", "train",
        "An equally weighted portfolio (50% each) holds two uncorrelated assets (correlation = 0) with annual standard deviations of 16% and 12%. What is the portfolio's standard deviation?",
        sigp16, lambda v: f"{v:.2f}%",
        [14.00, 11.50, 12.25, 13.00, 8.00, 9.50, 15.20, 10.75, 19.60],
        f"With zero correlation, portfolio variance = (0.5*16%)^2 + (0.5*12%)^2 = 64 + 36 = 100 -> std dev = {sigp16:.2f}% (NOT weighted average 14%!)."))

    # 17. Effective Annual Rate (EAR): 12% nominal compounded quarterly -> (1.03)^4 - 1 = 12.55%
    ear17 = ((1.03**4) - 1) * 100
    biz_all.append(q_item("BB17", "train",
        "A bank loan carries a 12% stated annual interest rate compounded quarterly. What is the Effective Annual Rate (EAR)?",
        ear17, lambda v: f"{v:.2f}%",
        [12.00, 12.24, 12.36, 12.68, 12.75, 13.00, 11.85, 12.15, 13.45],
        f"EAR = (1 + 0.12/4)^4 - 1 = (1.03)^4 - 1 = 1.125509 - 1 = {ear17:.2f}%."))

    # 18. After-tax salvage cash flow: Book value = $30k, Sold for $45k, Tax rate = 20% -> Tax on $15k gain = $3k -> After-tax cash = 45k - 3k = $42k
    at18 = 45000 - (45000 - 30000) * 0.20
    biz_all.append(q_item("BB18", "train",
        "A machine with a current tax book value of $30,000 is sold for $45,000 cash. At a 20% corporate tax rate, what is the net after-tax salvage cash flow?",
        at18, lambda v: f"${v:,.0f}",
        [36000, 39000, 45000, 48000, 33000, 40500, 43500, 27000, 41000],
        f"Taxable gain = $45,000 - $30,000 = $15,000; tax owed = 20% * 15,000 = $3,000. Net cash inflow = $45,000 - $3,000 = ${at18:,.0f}."))

    # 19. Cash Conversion Cycle: DIO=45, DSO=30, DPO=25 -> CCC = 45 + 30 - 25 = 50 days
    biz_all.append(q_item("BB19", "train",
        "A wholesaler reports Days Inventory Outstanding (DIO) of 45 days, Days Sales Outstanding (DSO) of 30 days, and Days Payables Outstanding (DPO) of 25 days. What is its Cash Conversion Cycle?",
        50, lambda v: f"{v} days",
        [40, 100, 35, 55, 60, 20, 75, 45, 30],
        "CCC = DIO + DSO - DPO = 45 + 30 - 25 = 50 days."))

    # 20. Price elasticity of demand: P goes 20 -> 25 (+25% or midpoint +22.2%), Q drops 100 -> 60 (-40% or midpoint -50%). Use explicit point elasticity or arc elasticity cleanly!
    # Ask point-elasticity or linear: Q = 200 - 4P at P = 20 -> Q = 120 -> e = (-4)*(20/120) = -2/3 = -0.67!
    el20 = -4 * (20 / 120)
    biz_all.append(q_item("BB20", "train",
        "A product's demand function is Q = 200 - 4P. What is the exact point price elasticity of demand when P = $20?",
        el20, lambda v: f"{v:.2f}",
        [-0.33, -0.50, -0.80, -1.00, -1.25, -1.50, -2.00, -4.00, -0.25],
        f"At P = 20, Q = 200 - 80 = 120. Point elasticity = (dQ/dP)*(P/Q) = (-4)*(20/120) = {el20:.2f}."))

    # 21. Forward FX covered interest parity: Spot S=1.20 USD/EUR, r_USD=5%, r_EUR=2% -> 1-yr Forward = 1.20 * (1.05 / 1.02) = 1.2353
    f21 = 1.20 * (1.05 / 1.02)
    biz_all.append(q_item("BB21", "train",
        "Under covered interest parity, the spot exchange rate is 1.2000 USD per EUR, the 1-year USD interest rate is 5%, and the 1-year EUR interest rate is 2%. What is the 1-year forward USD/EUR rate?",
        f21, lambda v: f"{v:.4f}",
        [1.1657, 1.2000, 1.2240, 1.2360, 1.2600, 1.1840, 1.2480, 1.2120, 1.2500],
        f"F = S * (1 + r_USD)/(1 + r_EUR) = 1.20 * (1.05 / 1.02) = {f21:.4f}."))

    # 22. Sharpe ratio: Portfolio return 14%, Rf 4%, std dev 12.5% -> (14-4)/12.5 = 0.80
    sh22 = (14.0 - 4.0) / 12.5
    biz_all.append(q_item("BB22", "train",
        "A fund achieved a 14.0% annual return with 12.5% standard deviation while the risk-free rate was 4.0%. What is the fund's Sharpe ratio?",
        sh22, lambda v: f"{v:.2f}",
        [1.12, 0.72, 0.90, 0.85, 0.64, 1.25, 0.96, 1.05, 0.50],
        f"Sharpe = (Rp - Rf)/sigma = (14.0% - 4.0%)/12.5% = {sh22:.2f}."))

    # 23. EPS diluted (convertible bonds? Wait use simpler Treasury Stock Method for options!):
    # Net income $2,000,000; 1,000,000 common shares; 200,000 options exercisable at $15 when avg market price = $25.
    # Proceeds = 200k*15 = $3M -> repurchases 3M/25 = 120k shares -> net new = 80k shares -> denom = 1,080,000 -> EPS = 2,000,000 / 1,080,000 = $1.85
    eps23 = 2000000 / 1080000
    biz_all.append(q_item("BB23", "train",
        "A firm earned $2,000,000 net income with 1,000,000 basic common shares. It also had 200,000 stock options outstanding at a $15 strike price, and the average market stock price was $25. Using the treasury stock method, what is diluted EPS?",
        eps23, lambda v: f"${v:.2f}",
        [2.00, 1.67, 1.79, 1.92, 1.74, 2.08, 1.54, 1.60, 1.96],
        f"Option proceeds = 200k * $15 = $3M -> repurchases 3M/$25 = 120k shares -> net incremental shares = 80k -> 1,080k diluted shares -> $2M / 1.08M = ${eps23:.2f}."))

    # 24. Tax marginal vs effective bracket: 10% up to $20k, 20% $20k-$60k, 30% above $60k. Taxable income $80k -> Tax = 2k + 8k + 6k = $16k -> effective rate = 20%
    biz_all.append(q_item("BB24", "train",
        "A progressive tax schedule charges 10% on the first $20,000 of income, 20% on income from $20,000 to $60,000, and 30% on income above $60,000. On $80,000 of taxable income, what is total tax owed?",
        16000, lambda v: f"${v:,}",
        [24000, 18000, 20000, 14000, 12000, 22000, 15000, 17000, 19000],
        "Tier 1: 10%*20k = $2,000. Tier 2: 20%*40k = $8,000. Tier 3: 30%*20k = $6,000. Total = $16,000."))

    # 25. Bad debt allowance (aging method): AR=$100k, estimated uncollectible=$4,500, existing credit balance in Allowance=$1,200 -> bad debt expense = 4500 - 1200 = $3,300
    biz_all.append(q_item("BB25", "train",
        "Accounts receivable ends the year at $100,000, and an aging schedule estimates $4,500 will be uncollectible. Before year-end adjustment, Allowance for Doubtful Accounts already has a $1,200 credit balance. What Bad Debt Expense should be recorded?",
        3300, lambda v: f"${v:,}",
        [4500, 5700, 1200, 2100, 3900, 6900, 2700, 4200, 3600],
        "Required ending credit balance = $4,500; minus existing credit $1,200 = $3,300 adjustment expense."))

    # 26. Perpetuity starting in Year 4! $1,000/yr starting t=4 forever at r=10% -> Value at t=3 is 1000/0.10 = $10,000 -> Discount back 3 years: 10,000 / 1.1^3 = $7,513.15
    pv26 = 10000 / (1.1**3)
    biz_all.append(q_item("BB26", "train",
        "A deferred perpetuity pays $1,000 annually forever, with the FIRST payment arriving at Year 4. At a 10% annual discount rate, what is its present value today (Year 0)?",
        pv26, lambda v: f"${v:,.2f}",
        [10000.00, 6830.13, 8264.46, 9090.91, 7117.80, 7721.73, 8548.04, 6209.21, 7938.32],
        f"Value at Year 3 (one year before first payment) = 1000/0.10 = $10,000. Discount 3 periods to Year 0: 10,000 / 1.1^3 = ${pv26:,.2f}."))

    # 27. Make-or-buy relevant cost (avoidable fixed cost vs sunk/allocated): Buy for $28 vs Make: DM $12, DL $8, VarOH $4, Avoidable Fixed $3 (Allocated Corporate $5 stays either way). Relevant cost to make = 12+8+4+3 = $27 vs Buy $28 -> save $1/unit!
    biz_all.append(q_item("BB27", "train",
        "A plant can buy a part externally for $28 each, or make 1,000 units internally with unit direct materials $12, direct labor $8, variable overhead $4, avoidable supervisor salary $3,000 total, plus $5,000 in unavoidable allocated headquarters overhead. What is the relevant total cost of making 1,000 units?",
        27000, lambda v: f"${v:,}",
        [32000, 24000, 28000, 29000, 30000, 25000, 22000, 35000, 20000],
        "Only avoidable costs are relevant: DM $12k + DL $8k + VarOH $4k + Avoidable Fixed $3k = $27,000 (allocated $5k occurs either way)."))

    # 28. Variance / Standard Costing Direct Materials Price Variance: (AP - SP) * AQ
    # Bought 5,000 lbs at $4.20/lb (actual), used 4,600 lbs, Standard Price = $4.00/lb. Material Price Variance at purchase = (4.20 - 4.00)*5000 = $1,000 Unfavorable
    biz_all.append(q_item("BB28", "train",
        "A factory purchased 5,000 kg of resin at $4.20/kg (standard price is $4.00/kg) and used 4,600 kg in production. What is the direct materials price variance computed at purchase?",
        1000, lambda v: f"${v:,} Unfavorable",
        [920, 80, 1600, 400, 2000, 1200, 600, 840, 1080],
        "Purchase price variance = (AP - SP) * AQ_purchased = ($4.20 - $4.00) * 5,000 = $1,000 Unfavorable."))

    # 29. Bond amortization effective interest: $100,000 face, 6% stated (pays $6,000), issued at $95,000 to yield 8%. Interest expense Yr 1 = 95,000 * 0.08 = $7,600 -> Ending carrying value = 95,000 + (7600 - 6000) = $96,600
    biz_all.append(q_item("BB29", "train",
        "A firm issues $100,000 par, 6% annual coupon bonds for $95,000 when the market yield is 8%. Under the effective-interest method, what is the bond's carrying value after Year 1?",
        96600, lambda v: f"${v:,}",
        [95000, 96000, 97000, 98000, 96250, 95800, 97400, 93400, 101600],
        "Year 1 interest expense = $95,000 * 8% = $7,600. Cash coupon = $6,000. Discount amortization = $1,600. New carrying value = 95,000 + 1,600 = $96,600."))

    # 30. Transfer price minimum (no idle capacity!): market price $40, variable cost $24, saved selling cost $3 -> min transfer price = $40 - $3 = $37!
    biz_all.append(q_item("BB30", "train",
        "Division A operates at full capacity selling motors externally at $40 each (variable manufacturing cost $24, avoidable external sales commission $3). What is the minimum acceptable internal transfer price to Division B?",
        37, lambda v: f"${v}",
        [24, 27, 40, 21, 32, 35, 38, 16, 43],
        "At full capacity: Min TP = Variable Cost + Lost Contribution Margin = $24 + ($40 - $24 - $3) = $37 (external market price minus saved commission)."))

    # 31. Portfolio Beta: 40% @ beta 1.5, 35% @ beta 0.8, 25% @ T-bills (beta 0) -> 0.60 + 0.28 + 0 = 0.88
    bp31 = 0.40 * 1.5 + 0.35 * 0.8 + 0.25 * 0.0
    biz_all.append(q_item("BB31", "train",
        "An investor places 40% of capital in Stock X (beta 1.5), 35% in Stock Y (beta 0.8), and 25% in risk-free Treasury bills (beta 0). What is the portfolio's beta?",
        bp31, lambda v: f"{v:.2f}",
        [1.15, 0.95, 0.77, 1.05, 0.82, 0.92, 1.13, 0.70, 1.25],
        f"Portfolio beta = 0.40(1.5) + 0.35(0.8) + 0.25(0) = 0.60 + 0.28 = {bp31:.2f}."))

    # 32. Target after-tax profit sales units: FC $60,000, price $50, VC $30, tax rate 25%, target AFTER-TAX profit $30,000 -> required pre-tax EBIT = 30k / 0.75 = 40k -> required CM = 100k -> units = 100k / 20 = 5,000
    biz_all.append(q_item("BB32", "train",
        "Fixed costs are $60,000, selling price is $50/unit, variable cost is $30/unit, and the tax rate is 25%. How many units must be sold to achieve an AFTER-TAX net income of $30,000?",
        5000, lambda v: f"{v:,} units",
        [4500, 4000, 5500, 3500, 6000, 4875, 4250, 3000, 5250],
        "Required pre-tax profit = $30,000 / (1 - 0.25) = $40,000. Required contribution margin = $60,000 + $40,000 = $100,000. At $20/unit CM -> 100,000 / 20 = 5,000 units."))

    # --- 5 Business PROBE items ---
    # PB1: Exact 2-yr semi-annual/annual bond yield/price
    pbp1 = 50 / 1.07 + 1050 / (1.07**2)
    biz_all.append(q_item("PB01_B", "probe",
        "A corporate two-year $1,000 par note pays 5% annually (next payout in 12 months). At a 7% market yield to maturity, determine the note's present market price.",
        pbp1, lambda v: f"${v:,.2f}",
        [960.00, 962.50, 964.33, 968.10, 975.00, 980.40, 1000.00, 953.46, 948.90],
        f"PV = 50/1.07 + 1050/1.07^2 = 46.7290 + 1050/1.1449 = 46.7290 + 917.1107 = ${pbp1:,.2f}."))

    # PB2: WACC
    pwacc = 0.70 * 10.0 + 0.30 * 5.0 * (1 - 0.20)
    biz_all.append(q_item("PB02_B", "probe",
        "A corporation uses 70% equity (cost 10.0%) and 30% debt (pre-tax yield 5.0%) with a 20% corporate tax rate. Compute its after-tax WACC.",
        pwacc, lambda v: f"{v:.2f}%",
        [8.50, 7.90, 8.80, 9.10, 7.60, 8.00, 9.40, 6.80, 7.20],
        f"After-tax debt cost = 5% * 0.8 = 4.0%. WACC = 0.70(10.0%) + 0.30(4.0%) = 7.0% + 1.2% = {pwacc:.2f}%."))

    # PB3: Binomial call pricing (no-arbitrage)
    # S0=100, u=1.15 (115), d=0.90 (90), r=5%, K=100 -> p = (105 - 90)/(115 - 90) = 15/25 = 0.60 -> Cu=15, Cd=0 -> C0 = 0.60*15/1.05 = 9/1.05 = 8.57
    pc3 = (0.60 * 15) / 1.05
    biz_all.append(q_item("PB03_B", "probe",
        "Suppose shares currently at $100 move in one step either up to $115 or down to $90, with a 5% one-period risk-free rate. Find the fair no-arbitrage price of a 1-step European call struck at $100.",
        pc3, lambda v: f"${v:.2f}",
        [9.00, 7.50, 8.10, 9.52, 6.43, 10.20, 7.14, 11.43, 5.71],
        f"Risk-neutral p = (1.05*100 - 90)/(115 - 90) = 15/25 = 0.60. Up payoff = $15, down = $0. C0 = (0.60 * 15)/1.05 = ${pc3:.2f}."))

    # PB4: DDB Year 2 depreciation
    pdep2 = 80000 * (1 - 0.5) * 0.5
    biz_all.append(q_item("PB04_B", "probe",
        "For machinery acquired at $80,000 (4-year service life, $4,000 salvage value), calculate second-year depreciation under the Double-Declining-Balance method.",
        pdep2, lambda v: f"${v:,.0f}",
        [18500, 37500, 41500, 10500, 15500, 23500, 16500, 29500, 12500],
        f"DDB rate = 2/4 = 50%. Year 1 dep = 50% * $80,000 = $40,000 (ending BV $40,000). Year 2 dep = 50% * $40,000 = ${pdep2:,.0f}."))

    # PB5: Deferred perpetuity at t=5
    pp5 = (1200 / 0.08) / (1.08**4)
    biz_all.append(q_item("PB05_B", "probe",
        "Evaluate today's fair value (Year 0) of an endowment distributing $1,200 annually forever, beginning with its first payout in Year 5 at an 8% discount rate.",
        pp5, lambda v: f"${v:,.2f}",
        [15000.00, 10208.75, 11907.48, 12859.60, 13888.89, 9452.54, 11340.00, 12150.25, 10545.10],
        f"Value at Year 4 (one year before first payment at t=5) = 1200/0.08 = $15,000. Discount 4 years: 15,000 / 1.08^4 = ${pp5:,.2f}."))

    train_biz = [it for sp, it in biz_all if sp == "train"]
    probe_biz = [it for sp, it in biz_all if sp == "probe"]
    assert len(train_biz) == 32 and len(probe_biz) == 5
    return train_biz, probe_biz, shots


def main() -> None:
    tok = load_qwen4_tokenizer(HF_DIR)
    forbid = load_forbidden(tok)

    tr_law, pr_law, sh_law = build_law_items()
    tr_biz, pr_biz, sh_biz = build_biz_items()

    sh_law_tr, sh_law_pr = sh_law[:3], sh_law[3:]
    sh_biz_tr, sh_biz_pr = sh_biz[:2], sh_biz[2:]

    train_rows = []
    probe_rows = []
    tr_ng12 = set()
    leaks = []

    def emit_train(items: list[dict], shots_pool: list[dict], fs_frac: float):
        n_fs = int(round(len(items) * fs_frac))
        for idx, it in enumerate(items):
            # Vary 2-shot vs 3-shot/1-shot while capping len <= 1450
            if idx < n_fs:
                k_shots = min(len(shots_pool), 3 if idx % 2 == 0 else 2)
                chosen_shots = [shots_pool[(idx + j) % len(shots_pool)] for j in range(k_shots)]
            else:
                chosen_shots = []
            while True:
                pfx, txt = fmt_multi_turn(it, chosen_shots, "train")
                ids = tok.encode(pfx + txt, add_special_tokens=False) + [248046]
                if len(ids) <= 1450 or not chosen_shots:
                    break
                chosen_shots = chosen_shots[:-1]
            assert len(ids) <= 1450, f"{it['id']} too long: {len(ids)}"
            hit12 = ngrams(ids, 12) & forbid["ng12"]
            hit16 = ngrams(ids, 16) & forbid["ng16"]
            if hit12 or hit16:
                leaks.append((it["id"], [tok.decode(list(h)) for h in list(hit12 | hit16)[:2]]))
            # Strip system prefix when tracking train-vs-probe independence
            sys_len = len(tok.encode("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n", add_special_tokens=False))
            tr_ng12.update(ngrams(ids[sys_len:], 12))
            train_rows.append({
                "id": it["id"],
                "domain": f"beyond_mcq_{it['category']}",
                "prefix": pfx,
                "text": txt,
                "eos": True,
                "n_shots": len(chosen_shots),
            })

    emit_train(tr_law, sh_law_tr, 0.65)
    emit_train(tr_biz, sh_biz_tr, 0.60)

    def emit_probe(items: list[dict], shots_pool: list[dict]):
        for idx, it in enumerate(items):
            chosen_shots = shots_pool[:2] if idx % 2 == 0 else []
            pfx, _ = fmt_multi_turn(it, chosen_shots, "probe")
            p_ids = tok.encode(pfx, add_special_tokens=False)
            assert len(p_ids) <= 1600
            hit12 = ngrams(p_ids, 12) & forbid["ng12"]
            hit16 = ngrams(p_ids, 16) & forbid["ng16"]
            if hit12 or hit16:
                leaks.append((it["id"], [tok.decode(list(h)) for h in list(hit12 | hit16)[:2]]))
            sys_len = len(tok.encode("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n", add_special_tokens=False))
            ov = ngrams(p_ids[sys_len:], 12) & tr_ng12
            if ov:
                leaks.append((f"{it['id']}:vs_train", [tok.decode(list(h)) for h in list(ov)[:2]]))
            probe_rows.append({
                "id": it["id"],
                "track": "mcq",
                "domain": f"beyond_mcq_{it['category']}",
                "prompt": pfx,
                "expected": it["expected"],
                "n_shots": len(chosen_shots),
            })

    emit_probe(pr_law, sh_law_pr)
    emit_probe(pr_biz, sh_biz_pr)

    if leaks:
        for cid, ex in leaks:
            print(f"LEAK {cid}: {ex!r}")
        raise AssertionError(f"{len(leaks)} leaks found")

    assert len(train_rows) == 73, f"Expected 73 train MCQs, got {len(train_rows)}"
    assert len(probe_rows) == 12, f"Expected 12 probe MCQs, got {len(probe_rows)}"

    os.makedirs(V7_DIR, exist_ok=True)
    with open(f"{V7_DIR}/v7b_beyond_mcq_train.jsonl", "w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(f"{V7_DIR}/v7b_beyond_mcq_probe.jsonl", "w", encoding="utf-8") as f:
        for r in probe_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n_fs_tr = sum(1 for r in train_rows if r["n_shots"] > 0)
    print(f"[v7b_gen_beyond_mcq] PASS: train={len(train_rows)} (fewshot={n_fs_tr}) probe={len(probe_rows)} leak=0")


if __name__ == "__main__":
    main()
