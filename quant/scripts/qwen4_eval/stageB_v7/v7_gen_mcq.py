#!/usr/bin/env python3
"""Synthesize 80 original 10-option (A-J) MCQs: 35 Law + 25 Business + 20 STEM/CS/Medicine, 0 test overlap."""
import json
import math
import random
from v7_common import HF_DIR, V7_DIR, load_forbidden, load_qwen4_tokenizer, ngrams


def make_mcq_prompt(category: str, question: str, options: list[str], correct_idx: int, seed_key: str) -> dict:
    assert len(options) == 10 and 0 <= correct_idx < 10
    assert len(set(options)) == 10, f"Duplicate option in {seed_key}: {options}"
    # Deterministic shuffle of options so correct letter distributes evenly across A-J
    rng = random.Random(seed_key)
    perm = list(range(10))
    rng.shuffle(perm)
    shuf_opts = [options[i] for i in perm]
    new_idx = perm.index(correct_idx)
    letter = "ABCDEFGHIJ"[new_idx]
    opts_block = "\n".join(f"({ 'ABCDEFGHIJ'[i] }) {opt}" for i, opt in enumerate(shuf_opts))
    q = (
        f"Question ({category}): {question.strip()}\n"
        f"Options:\n{opts_block}\n\n"
        'Think step by step, compare the key rule or calculation cleanly, and finish your answer with "The answer is (X)" where X is the correct option letter.'
    )
    return {
        "id": seed_key,
        "domain": category,
        "q": q,
        "expected_letter": letter,
        "correct_text": options[correct_idx],
    }


def build_law_35() -> list[dict]:
    items = [
        # Contracts (7)
        ("law_v7_01", "Contracts",
         "A buyer sent a signed purchase order for 500 steel valves for $20,000. Both parties are merchants. The seller replied with an acknowledgment form adding a clause requiring all disputes to be arbitrated in New York. The buyer's order had been silent on arbitration, neither form objected to additional terms, and arbitration is standard in the valve trade. Is the arbitration clause part of the contract?",
         [
             "Yes, because under UCC 2-207(2) between merchants, an additional term that does not materially alter the contract becomes part of the contract unless timely objected to.",
             "No, because under the common-law mirror-image rule, the acknowledgment operated as a counteroffer.",
             "Yes, solely because any term in a merchant confirmation automatically binds both parties regardless of materiality.",
             "No, because the Statute of Frauds requires arbitration clauses to be initialed separately by the buyer.",
             "No, because no contract was formed until the goods were physically shipped.",
             "Yes, because the buyer waived all objections by requesting price quotes prior to ordering.",
             "No, because arbitration clauses are void per se under UCC Article 2.",
             "No, because UCC 2-207 applies only to consumers and never to commercial merchants.",
             "Yes, solely as a liquidated damages stipulation under UCC 2-718.",
             "No, because the parol evidence rule bars any term in an acknowledgment form.",
         ], 0),
        ("law_v7_02", "Contracts",
         "On May 1, a homeowner mailed a signed offer to sell a painting for $4,000, stating 'reply by mail.' On May 3, the collector mailed an unambiguous acceptance. On May 4, before the homeowner received the acceptance, the collector sent an email purporting to reject the offer. On May 5, the homeowner received the rejection email and sold the painting to someone else; on May 6, the mailed acceptance arrived. Does the collector have an enforceable contract?",
         [
             "No, because although the mailbox rule made acceptance effective on dispatch, the collector is estopped after the seller relied on the earlier-received rejection.",
             "Yes, because the mailbox rule strictly makes every mailed acceptance irrevocable even if a faster rejection is relied upon.",
             "No, because an offer is automatically revoked upon dispatch of any email.",
             "No, because rejections take effect upon dispatch under the mailbox rule.",
             "Yes, because emails never qualify as valid contract rejections.",
             "No, because $4,000 paintings require a notarized deed.",
             "Yes, because the third-party buyer lacked good faith without checking the postal service.",
             "No, because there was no consideration for keeping the offer open until May 6.",
             "Yes, because acceptance by mail extinguishes all subsequent communications automatically.",
             "No, because an uncommunicated subjective intent to sell terminates the power of acceptance.",
         ], 0),
        ("law_v7_03", "Contracts",
         "A subcontractor contracted to install wiring in a warehouse for $40,000. Halfway through, copper prices surged unexpectedly by 35% due to a port closure, so the subcontractor asked for $5,000 more. Seeing no quick substitute, the general contractor signed a fair modification agreeing to $45,000 total. After completion, the general contractor paid only $40,000, citing the preexisting duty rule. Under UCC/modern law, who prevails?",
         [
             "The subcontractor, if UCC Article 2 governed a goods sale OR under modern Restatement common-law rules where a fair and equitable modification reflects unanticipated circumstances.",
             "The general contractor, because any price increase without a 30-day extension violates the preexisting duty rule with no exceptions.",
             "The subcontractor, solely under unjust enrichment for triple the contract price.",
             "The general contractor, because modifications in construction must be under seal.",
             "The subcontractor, because a port strike constitutes criminal duress by the contractor.",
             "The general contractor, because the Statute of Frauds invalidates all oral and written price modifications.",
             "The subcontractor, because promissory estoppel automatically voids the original $40,000 price.",
             "The general contractor, because subjective good faith is irrelevant once work begins.",
             "Neither party, because the 35% copper price jump voided the entire contract for mutual mistake.",
             "The subcontractor, because merchant firm-offer rules lock in every post-formation demand.",
         ], 0),
        ("law_v7_04", "Contracts",
         "A builder agreed to construct a custom deck for $18,000. The homeowner's cost of materials would have been zero; the builder anticipated spending $12,000 on lumber and labor. Before construction started, the homeowner repudiated when the builder had already purchased $3,000 of non-returnable custom-cut cedar and could not resell it for any salvage value. What are the builder's expectation damages?",
         [
             "$9,000 ($6,000 expected profit plus $3,000 already expended, since total recovery = contract price $18,000 minus avoided remaining costs $9,000).",
             "$18,000 (the full contract price regardless of avoided costs).",
             "$6,000 only (expected profit, excluding the $3,000 already spent on custom materials).",
             "$3,000 only (reliance expenditure, because profit is speculative on breach).",
             "$15,000 (contract price minus $3,000 sunk cost).",
             "$12,000 (estimated total cost of performance).",
             "$0, because no work was physically assembled on the homeowner's lot.",
             "$21,000 (contract price plus custom lumber invoice).",
             "$9,000 reduced by half for anticipatory mitigation.",
             "$1,500 (nominal damages plus half the lumber cost).",
         ], 0),
        ("law_v7_05", "Contracts",
         "A landlord verbally promised a supplier, 'Keep delivering produce to my tenant diner for the next 6 months; if they don't pay, I will personally pay you,' purely to keep his struggling tenant open so he could continue collecting rent. The supplier relied and delivered $5,000 of produce; the tenant defaulted. The landlord asserts the Statute of Frauds suretyship defense. Will the defense succeed?",
         [
             "No, because under the main-purpose (leading-object) exception, the landlord's promise was primarily motivated by his own direct economic benefit of keeping rent flowing.",
             "Yes, because every guarantee of another's debt must be in writing without exception.",
             "Yes, because produce sales over $500 trigger the UCC suretyship bar.",
             "No, solely because contracts lasting 6 months are exempt under the one-year prong even if they are suretyships.",
             "Yes, unless the tenant also signed the oral guarantee.",
             "No, because landlords are strictly jointly liable for all tenant debts by statute.",
             "Yes, because the parol evidence rule prohibits testimony about oral promises.",
             "No, because UCC 2-201 merchant confirmations validate purely oral suretyships.",
             "Yes, because there was no consideration supporting the landlord's promise.",
             "No, because past consideration supports future tenant deliveries.",
         ], 0),
        ("law_v7_06", "Contracts",
         "Two software firms executed a detailed written license agreement containing a merger clause stating it was the 'complete and exclusive agreement.' Before signing, they orally agreed that the licensee could terminate free of charge if regulatory approval failed. In litigation over an early termination fee, may the licensee introduce that prior oral condition?",
         [
             "Yes, if the court applies the Restatement exception allowing parol evidence to prove an oral condition precedent to the effectiveness of the contract, unless contradicted by express terms.",
             "No, because a merger clause bars evidence of fraud, duress, and conditions precedent alike.",
             "Yes, because the parol evidence rule applies only to real estate contracts.",
             "No, because post-contract oral statements are barred by the parol evidence rule.",
             "Yes, solely to triple statutory damages under the UCC.",
             "No, because software licenses cannot be subject to conditions.",
             "Yes, because prior oral side-agreements always supersede written merger clauses even when directly contradictory.",
             "No, because an integration clause removes subject-matter jurisdiction over defenses.",
             "Yes, only if the oral agreement occurred five years after signing.",
             "No, because conditions precedent violate the preexisting duty rule.",
         ], 0),
        ("law_v7_07", "Contracts",
         "A museum hired an artisan to restore an antique mural for $15,000, payable on completion. After finishing 80% of the mural (reasonable value $11,000), a lightning strike unrelated to either party's fault burned down the museum building. Can the artisan recover anything?",
         [
             "Yes, restitution for the benefit conferred or reasonable value of services performed prior to discharge by impossibility/impracticability (noting courts vary on whether destroyed partially restored property conferred net benefit, though modern restitution allows value of part performance).",
             "No, because full completion is an unexcused express condition precedent to any recovery, leaving $0 even in restitution.",
             "Yes, the full $15,000 contract price plus $5,000 punitive damages for negligence.",
             "No, because the artisan assumed strict liability for lightning under UCC risk-of-loss rules.",
             "Yes, $15,000 expectation damages minus $0 saved.",
             "No, because impossibility destroys both contract and restitution remedies automatically.",
             "Yes, solely through specific performance forcing the museum to rebuild.",
             "No, because the Statue of Frauds bars recovery when a building burns.",
             "Yes, double the hourly rate under the mailbox rule.",
             "No, because fire is a foreseeable risk that bars impracticability whenever a building exists.",
         ], 0),

        # Torts (7)
        ("law_v7_08", "Torts",
         "A delivery truck driver negligently sideswiped a parked sedan at low speed. Inside the trunk of the sedan were unmarked vintage fireworks that exploded from the jolt, shattering glass two blocks away and injuring a pedestrian sitting inside a cafe. Under Justice Cardozo's majority rule in Palsgraf, how would a court analyze the pedestrian's negligence claim against the trucking company?",
         [
             "No duty was owed to the pedestrian because she was an unforeseeable plaintiff outside the apparent zone of danger from a minor fender-bender.",
             "Duty was owed to everyone in the world whenever any negligent act occurs anywhere, satisfying Cardozo's test.",
             "The pedestrian wins automatically under strict liability for driving a commercial vehicle.",
             "The driver is insulated solely because the sedan owner is liable under criminal conspiracy.",
             "Cardozo held that foreseeability goes only to damages calculation, never to duty.",
             "The pedestrian recovers because broken cafe windows constitute transferred intent.",
             "The trucking company is barred from raising foreseeability if the truck violated a parking ordinance.",
             "The sedan owner's fireworks are irrelevant because proximate cause never cuts off chains of causation.",
             "Strict products liability against the cafe owner defeats the pedestrian's claim.",
             "Cardozo required actual malice before any negligence duty attaches.",
         ], 0),
        ("law_v7_09", "Torts",
         "A shopper browsing a quiet department store aisle was struck on the head by a heavy boxed microwave that fell from an upper display shelf only employees could reach with ladders. No eyewitness saw anyone touch the shelf. To reach the jury on negligence under res ipsa loquitur, what must the plaintiff show?",
         [
             "The accident is of a kind that ordinarily does not occur without negligence, the instrumentality was within the defendant's exclusive control, and it was not due to the plaintiff's own voluntary act.",
             "Exact proof of which employee negligently stacked the box at what hour.",
             "That microwaves are an abnormally dangerous ultra-hazardous instrumentality.",
             "That the store had written a confession admitting malice.",
             "Proof beyond a reasonable doubt that another shopper touched nothing in the past month.",
             "That the plaintiff was an invited business licensee who waived premise warnings.",
             "Proof that the store violated an explicit federal OSHA microwave regulation.",
             "That the plaintiff suffered at least $75,000 in medical bills to invoke res ipsa loquitur.",
             "Res ipsa loquitur shifts the burden of persuasion to the plaintiff to disprove contributory negligence only.",
             "Exclusive control is unnecessary even if customers routinely pulled boxes off that top shelf by hand.",
         ], 0),
        ("law_v7_10", "Torts",
         "A bakery purchased a commercial mixer from an authorized kitchen-equipment retailer. Unknown to anyone, a defective weld inside the motor housing snapped during normal dough mixing, causing a metal blade to fly across the kitchen and injure an intern standing nearby who never operated or bought the machine. Can the intern recover against the retailer in strict products liability?",
         [
             "Yes, because commercial retailers in the distribution chain are strictly liable for manufacturing defects causing physical harm to foreseeable bystanders as well as purchasers.",
             "No, because lack of horizontal privity bars bystanders from suing in strict products liability.",
             "No, because the retailer did not manufacture the weld and was not personally negligent in inspecting it.",
             "Yes, solely if the intern first obtains a judgment against the baker.",
             "No, because strict products liability covers only express breach of warranty under UCC 2-313.",
             "Yes, only if the defect was an obvious open and patent hazard.",
             "No, because commercial bakery kitchens assume the risk of all equipment failures.",
             "Yes, solely if the retailer was a casual one-time seller at a charity auction.",
             "No, because economic loss rule bars recovery for bodily injury caused by machines.",
             "Yes, because the bakery intern is considered a merchant under Article 2.",
         ], 0),
        ("law_v7_11", "Torts",
         "A store security guard falsely accused a customer of pocketing earrings and locked her in an empty windowless office for four hours without food or phone access while reviewing CCTV footage that clearly showed in the first five minutes that she had paid at the register. Under the shopkeeper's privilege, is the store liable for false imprisonment?",
         [
             "Yes, because even if initial detention was supported by reasonable suspicion, detaining her for four hours—far beyond a reasonable time once cleared by video—exceeded the privilege.",
             "No, because the shopkeeper's privilege grants absolute immunity for up to 24 hours.",
             "No, because the customer suffered no physical bruises.",
             "Yes, solely because false imprisonment requires locking someone up overnight.",
             "No, if the guard subjectively believed shoplifting was common in that mall.",
             "Yes, only if the guard used deadly force during the detention.",
             "No, because paying customers implicitly consent to unlimited back-room audits.",
             "Yes, solely under strict products liability for faulty security locks.",
             "No, because false imprisonment does not apply in retail stores.",
             "Yes, only if the guard published the accusation in a newspaper.",
         ], 0),
        ("law_v7_12", "Torts",
         "Intending to frighten his neighbor, a prankster threw a rock near the neighbor's feet. Unknown to the prankster, a courier stood just behind a hedge; the rock missed the neighbor, bounced, and broke the courier's ankle. Which intentional tort theory supports the courier's battery claim?",
         [
             "Transferred intent: intent to commit assault against the neighbor transfers to support battery against the injured courier.",
             "Res ipsa loquitur, because flying rocks speak for themselves.",
             "Negligence per se, because throwing rocks is a felony everywhere.",
             "There is no battery, because intent cannot transfer across different victims or between assault and battery.",
             "Respondeat superior, making the neighbor vicariously liable for the courier.",
             "Private necessity, which makes the prankster liable only for treble punitive damages.",
             "Attractive nuisance, since hedges attract pedestrians.",
             "Strict liability for abnormally dangerous rock throwing.",
             "Invasion of privacy by public disclosure of private facts.",
             "Battery fails unless the prankster personally knew the courier's name and intended broken bones.",
         ], 0),
        ("law_v7_13", "Torts",
         "A newspaper mistakenly published a false article claiming the mayor took bribes, after an editor skipped basic verification despite a source warning that the tip looked fabricated. The mayor sues for defamation. What fault standard must the mayor prove under New York Times v. Sullivan?",
         [
             "Actual malice—publishing with knowledge of falsity or reckless disregard for the truth (serious doubts as to truth), proven by clear and convincing evidence.",
             "Simple negligence—what a reasonably prudent journalist would have checked.",
             "Strict liability—because bribery allegations are slander per se regardless of public office.",
             "Intentional infliction of emotional distress by extreme physical force.",
             "Only actual pecuniary loss without needing to show any falsity.",
             "Actual malice defined merely as personal ill-will or political hatred toward the mayor.",
             "Proof beyond a reasonable doubt that the newspaper went bankrupt.",
             "Res ipsa loquitur, shifting the burden onto the newspaper to prove good faith.",
             "Public officials are completely barred from ever suing newspapers for defamation.",
             "Commercial speech scrutiny requiring intermediate review.",
         ], 0),
        ("law_v7_14", "Torts",
         "A courier employed to deliver packages on a downtown route stopped two blocks off his route for 10 minutes to buy coffee, and while pulling back toward his next delivery stop negligently struck a cyclist. Is the employer vicariously liable under respondeat superior?",
         [
             "Yes, because a brief two-block personal errand near the route is a minor 'detour' within the scope of employment rather than an independent 'frolic.'",
             "No, because any deviation from a direct GPS path automatically terminates agency.",
             "No, because employees driving company vans are independent contractors for coffee stops.",
             "Yes, solely under strict liability for coffee sales.",
             "No, unless the employer explicitly ordered the courier to drink coffee.",
             "Yes, only if the cyclist was also an employee of the same company.",
             "No, because respondeat superior covers only intentional batteries, not negligent driving.",
             "Yes, because employers are strictly liable even for a 100-mile weekend personal vacation.",
             "No, because pulling out of a parking space is a superseding criminal act.",
             "Yes, solely if the courier was paid an annual salary rather than hourly.",
         ], 0),

        # Evidence (7)
        ("law_v7_15", "Evidence",
         "Immediately after seeing a delivery van run a red light and collide with a sedan, an uninjured bystander waiting at the crosswalk said calmly to her friend, 'That blue van just blew right through the red light.' At trial, the bystander is available but has forgotten the color of the light; can the friend testify to the bystander's statement under the Federal Rules of Evidence?",
         [
             "Yes, as a present sense impression (FRE 803(1)), which covers statements describing an event made while or immediately after perceiving it, even without excitement or unavailability.",
             "No, because FRE 803(1) requires the declarant to be physically unavailable at trial.",
             "No, because calm speech disqualifies both present sense impression and excited utterance.",
             "Yes, solely as a dying declaration because a collision occurred.",
             "No, because out-of-court statements by non-party witnesses are always inadmissible hearsay.",
             "Yes, only if the bystander wrote the statement down and notarized it.",
             "No, unless the friend also personally saw the red light.",
             "Yes, solely under the co-conspirator exemption.",
             "No, because forgetting at trial destroys admissibility of contemporaneous statements.",
             "Yes, solely as prior testimony under oath.",
         ], 0),
        ("law_v7_16", "Evidence",
         "Following a slip-and-fall on a grocery store's wet entryway, the store installed non-slip rubber mats the very next morning. At trial, the store president testifies, 'Rubber mats wouldn't even fit cleanly there—it was impossible to install anything on that tile.' May the plaintiff introduce photos of the newly installed mats?",
         [
             "Yes, because although subsequent remedial measures (FRE 407) are inadmissible to prove negligence, they are admissible for impeachment or to prove feasibility when disputed.",
             "No, because FRE 407 imposes an absolute ban on subsequent remedial measures for every purpose.",
             "Yes, as direct substantive proof that the store admitted negligence the night before.",
             "No, unless the store was criminally indicted for maintaining unsafe floors.",
             "Yes, solely under the ancient documents hearsay exception.",
             "No, because feasibility is never relevant in slip-and-fall trials.",
             "Yes, only if the mats were installed at least two years after the accident.",
             "No, because photographs of stores always violate the Best Evidence Rule.",
             "Yes, because FRE 407 excludes only written repairs, never physical mats.",
             "No, unless the mats failed a federal safety inspection.",
         ], 0),
        ("law_v7_17", "Evidence",
         "In a federal civil negligence suit arising out of a multi-car crash, a mortally injured passenger whispered to a paramedic, 'The SUV swerved into my lane—I know I'm not going to make it.' Two hours later, the passenger died. The plaintiff offers the statement against the SUV driver. Under FRE 804(b)(2), is the statement admissible?",
         [
             "Yes, because under FRE 804(b)(2), dying declarations made under belief of imminent death concerning the cause or circumstances are admissible in homicide prosecutions AND civil cases.",
             "No, because dying declarations are strictly limited to criminal homicide trials under the Federal Rules.",
             "No, because paramedics are medical personnel barred from testifying to patient statements.",
             "Yes, only if the passenger actually survived to testify.",
             "No, because the statement was not given under oath at a deposition.",
             "Yes, even if the passenger thought he only had a minor sprained ankle.",
             "No, because the Confrontation Clause bars dying declarations in civil suits.",
             "Yes, solely if it qualifies as an opposing party's statement.",
             "No, unless at least three eyewitnesses corroborated the whisper.",
             "Yes, exclusively in state probate proceedings.",
         ], 0),
        ("law_v7_18", "Evidence",
         "During a robbery prosecution where the defendant claims he was mistakenly identified, the prosecution seeks to introduce evidence that two weeks earlier the defendant stole the exact custom getaway motorcycle used in this robbery, using the same lock-bypass technique. How does FRE 404(b) treat this evidence?",
         [
             "Admissible for non-character purposes—such as identity, modus operandi, preparation, or plan—subject to FRE 403 balancing.",
             "Categorically inadmissible under FRE 404(a), because prior crimes can never be admitted in a criminal trial.",
             "Admissible solely to prove the defendant has a general propensity to commit robberies.",
             "Inadmissible unless the defendant first testifies about his peaceful character.",
             "Admissible only if the defendant was already convicted in a federal court for the motorcycle theft.",
             "Categorically barred by the Best Evidence Rule unless the motorcycle is brought into the courtroom.",
             "Admissible exclusively for impeachment if the defendant has felony perjury convictions.",
             "Inadmissible unless it occurred on the exact same calendar day as the charged robbery.",
             "Admissible automatically without any FRE 403 balancing test.",
             "Inadmissible under the attorney-client privilege.",
         ], 0),
        ("law_v7_19", "Evidence",
         "During a grand jury proceeding under oath, a witness testified that she saw the defendant hold a crowbar. At the criminal trial, the witness takes the stand and testifies she never saw any crowbar. The prosecutor offers the grand jury transcript as substantive evidence that the defendant held the crowbar. Is it admissible as substantive non-hearsay under FRE 801(d)(1)(A)?",
         [
             "Yes, because a prior inconsistent statement of a testifying witness subject to cross-examination, given under oath at a trial, hearing, or grand jury proceeding, is non-hearsay and admissible substantively.",
             "No, because prior inconsistent statements can never be used substantively, only to impeach credibility.",
             "No, because defense counsel could not cross-examine the witness inside the grand jury room.",
             "Yes, even if the witness refuses to take the stand or cannot be cross-examined at trial.",
             "No, unless the grand jury statement was also published in a business record.",
             "Yes, solely to refresh the witness's memory without admitting the transcript into evidence.",
             "No, because grand jury transcripts violate the rule against leading questions.",
             "Yes, only in civil contract trials, never criminal prosecutions.",
             "No, because a witness's change of story is privileged under work-product doctrine.",
             "Yes, exclusively if the prior statement was unsworn police station notes.",
         ], 0),
        ("law_v7_20", "Evidence",
         "After a warehouse chemical spill, corporate in-house counsel interviewed mid-level plant operators confidentially under senior management's directive to evaluate legal liability and advise the board. In federal litigation, opposing counsel demands the interview notes, arguing mid-level operators are outside the 'control group.' How does Upjohn v. United States resolve this?",
         [
             "The communications are protected by corporate attorney-client privilege under Upjohn because they concerned matters within the employees' corporate duties to enable counsel to render legal advice.",
             "Opposing counsel wins because federal courts strictly apply the narrow 'control group' test.",
             "No privilege exists unless every plant operator is a licensed attorney.",
             "The privilege is waived whenever the corporation holds board meetings.",
             "Privilege covers only communications between the CEO and outside patent counsel.",
             "The underlying raw physical facts known by the operators become privileged too, barring anyone from deposing them.",
             "Privilege fails unless the operators personally paid the attorney's retainer.",
             "Corporate entities have no attorney-client privilege in federal question cases.",
             "All internal business emails automatically receive attorney-client privilege regardless of legal purpose.",
             "Opposing counsel gets the notes unless the plant had fewer than 50 workers.",
         ], 0),
        ("law_v7_21", "Evidence",
         "To prove a hospital's accounting ledger balance, a plaintiff calls the hospital's new records custodian (hired last month) to authenticate computer-generated billing entries made automatically two years ago in the ordinary course of business. The defense objects that the custodian was not yet employed when the entries were typed. How should the judge rule under FRE 803(6)?",
         [
             "Overrule the objection: a qualified custodian only needs to know the business's regular record-keeping system, not have personal knowledge of or employment during the specific entry.",
             "Sustain the objection: only the specific clerk who typed the numbers can authenticate business records.",
             "Sustain the objection: computer records are inadmissible hearsay unless printed and signed in ink.",
             "Overrule solely under the dying declaration exception.",
             "Sustain unless the plaintiff also brings the original server hardware under the Best Evidence Rule.",
             "Overrule only in criminal tax trials.",
             "Sustain because two-year-old records violate the present sense impression immediacy rule.",
             "Overrule because all business documents are immune from authentication requirements.",
             "Sustain unless the hospital waived hearsay by hiring the new custodian.",
             "Overrule solely because the ledger is an ancient document (>20 years old).",
         ], 0),

        # Criminal Law & CrimPro (7)
        ("law_v7_22", "Criminal Law",
         "Two accomplices robbed a liquor store at gunpoint. Inside the store, the store clerk pulled out a licensed shotgun and fatally shot one of the accomplices while defending the register. The surviving accomplice is charged with felony murder for his partner's death. Under the majority 'agency' theory of felony murder, is the surviving accomplice guilty of felony murder?",
         [
             "No, under the agency theory, felony murder does not attach when a justified third party (the clerk or police) fires the fatal shot rather than a co-felon acting in furtherance of the felony.",
             "Yes, because under the agency theory every death during a felony is strictly imputed to all accomplices regardless of who pulled the trigger.",
             "Yes, solely because the victim was an accomplice rather than a bystander.",
             "No, because robbery is not an inherently dangerous felony.",
             "Yes, because transferred intent turns the clerk's justified self-defense into an illegal felony homicide.",
             "No, because felony murder requires premeditated intent to kill with poison.",
             "Yes, exclusively if the surviving accomplice carried no weapon.",
             "No, unless the accomplice personally consented in writing to being shot.",
             "Yes, under the Pinkerton civil-forfeiture doctrine.",
             "No, because double jeopardy merges felony murder into petty larceny.",
         ], 0),
        ("law_v7_23", "Criminal Law",
         "A thief reached into a commuter's coat pocket on a crowded train intending to steal her wallet, unaware that the pocket was completely empty. Charged with attempted larceny, the thief argues 'legal impossibility' because stealing from an empty pocket is impossible. How does modern criminal law treat this defense?",
         [
             "This is factual impossibility, which is NO defense to attempt because the thief had the mens rea and committed an overt act toward what would be a crime if facts were as believed.",
             "This is true legal impossibility, requiring acquittal because no property existed in the pocket.",
             "Factual impossibility acquits the defendant whenever the crime could never succeed.",
             "Attempt fails unless the thief succeeds in removing at least $1.",
             "Double jeopardy bars charging attempt without a completed theft.",
             "The Model Penal Code abolishes all attempt liability for pickpocketing.",
             "The thief is guilty only of solicitation.",
             "Attempt requires strict liability without any specific intent to steal.",
             "Legal impossibility applies whenever a victim lacks valuables.",
             "Acquittal is mandatory under Wharton's Rule.",
         ], 0),
        ("law_v7_24", "Criminal Law",
         "Under the federal Pinkerton doctrine, three conspirators agreed to distribute counterfeit currency. While two conspirators remained at a safe house, the third conspirator reasonably and foreseeably bribed a dock inspector to let a crate pass—an act the first two never specifically discussed. Are the two conspirators at the safe house liable for the substantive bribery offense?",
         [
             "Yes, under Pinkerton, conspirators are vicariously liable for substantive crimes committed by co-conspirators in furtherance of and reasonably foreseeable from the conspiracy.",
             "No, because conspiracy liability never extends to substantive crimes not personally committed or explicitly aided.",
             "No, because under the Model Penal Code Pinkerton is mandatory across all federal courts and bars bribery attribution.",
             "Yes, only if the bribery merged into conspiracy to vanish after conviction.",
             "No, unless the two conspirators physically drove to the dock.",
             "Yes, even for completely unforeseeable personal crimes unrelated to the conspiracy's goals.",
             "No, because Wharton's Rule prevents conspiracy to distribute currency from ever existing.",
             "Yes, solely if the bribery failed to occur.",
             "No, because bribery requires at least four actors under common law.",
             "Yes, exclusively under the Sixth Amendment Confrontation Clause.",
         ], 0),
        ("law_v7_25", "Criminal Law",
         "A police officer validly arrested a driver for driving with a suspended license, handcuffed him, and locked him securely inside the back of a locked patrol cruiser. No other passengers were present and the cruiser was 25 feet from the driver's locked sedan. May the officer search the passenger compartment of the sedan as a 'search incident to lawful arrest' under Arizona v. Gant?",
         [
             "No, under Gant, once the arrestee is secured and cannot access the vehicle interior, a search incident to arrest is invalid unless it is reasonable to believe the vehicle contains evidence of the offense of arrest (which suspended license lacks).",
             "Yes, because New York v. Belton allows automatic vehicle searches incident to every traffic arrest regardless of handcuffing.",
             "Yes, because driving with a suspended license always gives reason to search the glovebox for license evidence.",
             "No, because police may never arrest drivers for license offenses.",
             "Yes, solely under the plain-view exception regardless of whether anything is visible.",
             "No, because automobile searches always require a judicial warrant without exception.",
             "Yes, if the officer searches within 30 minutes even after towing the car to a garage.",
             "No, unless the driver voluntarily reads his own Miranda rights first.",
             "Yes, under the emergency medical-aid exception.",
             "No, because the Third Amendment protects parked sedans.",
         ], 0),
        ("law_v7_26", "Criminal Law",
         "An officer pulled a motorist over for speeding at night, briefly checked his license and registration on the roadside, and asked casually, 'Have you had anything to drink tonight?' before issuing a ticket. The motorist answered without receiving Miranda warnings. Was the motorist in 'custody' for Miranda purposes?",
         [
             "No, under Berkemer v. McCarty, a routine brief public traffic stop is presumptively non-custodial for Miranda unless the motorist is subjected to treatment equivalent to formal arrest.",
             "Yes, because any motorist pulled over by flashing police lights is automatically in Miranda custody.",
             "Yes, solely because the officer asked a question about alcohol.",
             "No, because Miranda warnings apply only inside prison buildings, never on streets.",
             "Yes, because speeding tickets trigger the Sixth Amendment right to counsel automatically.",
             "No, because traffic stops are immune from the Fourth Amendment as well.",
             "Yes, unless the motorist signed a written waiver before stepping on the gas.",
             "No, solely because questions at night are exempt under exigent circumstances.",
             "Yes, because temporary Terry-like questioning always requires Miranda warnings.",
             "No, solely because the car was owned by a rental agency.",
         ], 0),
        ("law_v7_27", "Criminal Law",
         "While lawfully executing a search warrant for a stolen 65-inch flat-screen television in an apartment, a detective opened a small desk jewelry box, saw a bag of white powder inside, and immediately seized it. Was the warrantless seizure valid under the plain-view doctrine?",
         [
             "No, because opening a small jewelry box exceeded the permissible scope of a search for a 65-inch television, so the officer was not lawfully in a viewing position for the interior of the box.",
             "Yes, because any search warrant authorizes inspecting every drawer and container in the home.",
             "Yes, because illegal drugs are always in plain view once an officer steps inside the front door.",
             "No, solely because plain view never covers white powder without a separate chemical warrant.",
             "Yes, under the search-incident-to-arrest exception even before any arrest.",
             "No, because televisions cannot be listed on search warrants.",
             "Yes, because the good-faith exception covers exceeding warrant scope.",
             "No, solely because the apartment was rented rather than owned.",
             "Yes, under the open-fields doctrine.",
             "No, unless a neighbor photographed the jewelry box first.",
         ], 0),
        ("law_v7_28", "Criminal Law",
         "An angry homeowner hired an arsonist for $2,000 to burn down a rival's vacant barn next week, paying half up front. The arsonist took the money and never bought matches or approached the barn. At common law, has the homeowner committed solicitation, and does solicitation merge if the arsonist later burns the barn?",
         [
             "Yes, solicitation was complete upon asking/enticing the arsonist to commit arson; if the arson is later completed, solicitation merges into the completed offense (or conspiracy/accomplice liability).",
             "No, solicitation requires the solicited person to buy fuel or take a substantial step.",
             "Yes, and at common law solicitation never merges into the completed crime, allowing double punishment.",
             "No, because paying money converts solicitation into lawful commercial agency.",
             "No, because burning a vacant barn cannot be solicitation.",
             "Yes, solely under strict liability without needing specific intent that the barn be burned.",
             "No, because solicitation requires at least three co-conspirators.",
             "Solicitation exists only under civil tort law, never criminal law.",
             "Yes, and the arsonist's refusal operates as a retroactive defense wiping out the homeowner's crime.",
             "No, unless the barn exceeded $50,000 in market value.",
         ], 0),

        # Civil Procedure / ConLaw / Property (7)
        ("law_v7_29", "Civil Procedure",
         "A plaintiff domiciled in Texas filed a federal diversity suit against a defendant domiciled in Ohio for $90,000 in state-law breach of contract damages. Six months before filing, the plaintiff had moved permanently to Ohio with intent to stay, though he still kept a Texas driver's license and voting registration. Does federal diversity jurisdiction exist?",
         [
             "No, because diversity is tested at filing by domicile (physical presence + intent to remain indefinitely), making both parties Ohio citizens and defeating complete diversity.",
             "Yes, because retaining a driver's license and voter card permanently locks in Texas domicile.",
             "Yes, because diversity only needs to exist at the time the contract was signed.",
             "No, solely because $90,000 fails to exceed the $75,000 threshold.",
             "Yes, because minimal diversity suffices for standard 28 U.S.C. 1332(a) actions.",
             "No, because breach of contract cannot be heard in federal court even with diverse citizens.",
             "Yes, because an intent to live in Ohio indefinitely counts as temporary residence only.",
             "No, because diversity requires citizens of three different states.",
             "Yes, unless the defendant objects within 24 hours of service.",
             "No, because corporations are never citizens of Ohio.",
         ], 0),
        ("law_v7_30", "Civil Procedure",
         "In a diversity negligence suit in federal court where state law sets a 2-year statute of limitations and federal Rule 3 states an action is 'commenced' on filing, the plaintiff filed the complaint on day 729 but served process on day 740—under state law requiring service within the 2-year period to stop the clock. Which rule governs?",
         [
             "The state service-commencement rule governs under Erie/Walker, because federal Rule 3 does not displace state statutes of limitations tolling rules in diversity cases.",
             "Federal Rule 3 governs under Hanna, saving the claim purely because the complaint was filed with the clerk before day 730.",
             "The federal common-law laches doctrine substitutes a 10-year limit.",
             "State statutes of limitations are purely procedural under Erie and never apply in federal court.",
             "The Seventh Amendment guarantees a jury trial before any limitations ruling.",
             "Both rules fail, giving the plaintiff an automatic 90-day grace extension regardless of state law.",
             "Federal courts apply whichever state's statute of limitations gives the plaintiff more time.",
             "Rule 3 displaces state law because filing triggers federal supremacy even when state law requires service.",
             "Diversity jurisdiction vanishes automatically once limitations expires.",
             "Only federal criminal limitation periods apply in diversity tort actions.",
         ], 0),
        ("law_v7_31", "Constitutional Law",
         "A state-owned cement plant, financed and operated by the state government, adopted a policy selling cement exclusively to in-state contractors during a construction boom while refusing out-of-state buyers. Out-of-state builders challenge the policy under the Dormant Commerce Clause. How should the Supreme Court rule?",
         [
             "Uphold the policy under the market-participant exception: when a state buys or sells goods directly as a market actor rather than a regulator, it may favor its own citizens.",
             "Strike down the policy as per se unconstitutional discrimination against interstate commerce with no exceptions.",
             "Strike down the policy under the Privileges and Immunities Clause of the Fourteenth Amendment for corporations.",
             "Uphold the policy only if Congress first passes a constitutional amendment.",
             "Strike down the policy under the Contracts Clause as an impairment of private mortgages.",
             "Uphold the policy solely under the Third Amendment.",
             "Strike down the policy because states are strictly prohibited from owning commercial plants.",
             "Uphold the policy only under strict scrutiny if no other cement exists worldwide.",
             "Invalidate the policy as an unlawful bill of attainder.",
             "Dismiss because builders lack standing under the Twenty-First Amendment.",
         ], 0),
        ("law_v7_32", "Constitutional Law",
         "A city enacted an ordinance banning amplified sound trucks in residential neighborhoods between 11:00 PM and 7:00 AM regardless of the topic or viewpoint broadcast, leaving daytime hours and unamplified leaflets freely open. Under First Amendment doctrine for traditional public forums, what level of scrutiny applies?",
         [
             "Intermediate scrutiny for content-neutral time, place, or manner regulations: narrowly tailored to serve a significant government interest and leaving open ample alternative channels.",
             "Strict scrutiny, requiring a compelling interest and least restrictive means, because all sound ordinances are content-based.",
             "Rational basis review, because streets are never public forums.",
             "Zero First Amendment protection, because loudspeakers are commercial speech.",
             "Per se invalidation as an unconstitutional prior restraint on printing.",
             "Strict scrutiny solely because nighttime speech is political speech.",
             "The Lemon Establishment test.",
             "Ex post facto scrutiny under Article I.",
             "Non-public forum reasonableness review applicable only inside post offices.",
             "Absolute First Amendment immunity forbidding any decibel or hour limits.",
         ], 0),
        ("law_v7_33", "Property",
         "Owner conveyed Greenacre to Buyer1, who never recorded. Later, Owner conveyed Greenacre to Buyer2, a bona fide purchaser for value without notice, who promptly recorded. Next, Buyer2 conveyed Greenacre to Buyer3, who had ACTUAL knowledge of Buyer1's unrecorded prior deed. In a notice or race-notice jurisdiction, who owns Greenacre?",
         [
             "Buyer3 prevails under the shelter rule: a grantee taking from a protected BFP (Buyer2) steps into the BFP's shoes even if Buyer3 had notice of the prior unrecorded claim.",
             "Buyer1 prevails against Buyer3 because Buyer3 was not a bona fide purchaser without notice.",
             "Owner retains title because both deeds violated the Rule Against Perpetuities.",
             "Buyer1 prevails solely in race-notice states because recording first is irrelevant.",
             "Greenacre reverts to Buyer2 automatically.",
             "Buyer3 loses unless she paid double fair market value.",
             "The county recorder holds Greenacre in constructive trust for Buyer1.",
             "Only an adverse possessor for 50 years can cure Buyer3's notice.",
             "Buyer1 prevails because prior-in-time always beats prior-in-record even against a BFP.",
             "Neither Buyer1 nor Buyer3 holds title; both split a tenancy by the entirety.",
         ], 0),
        ("law_v7_34", "Property",
         "A commercial tenant signed a 5-year office lease. In year 2, the building's central HVAC failed during July, raising office temperatures to 102 F for three weeks despite repeated written notices to the landlord who refused repairs. The tenant waited two full years while paying full rent, and only moved out in year 4 citing constructive eviction from the summer heat. Does constructive eviction succeed?",
         [
             "No, because constructive eviction requires the tenant to vacate the premises within a reasonable time after the substantial interference; waiting two years waives the claim for that breach.",
             "Yes, because a tenant may stay for the remaining years and still assert retroactive constructive eviction after moving out years later.",
             "Yes, solely because failing HVAC constitutes actual partial physical eviction.",
             "No, because commercial leases never carry any covenant of quiet enjoyment.",
             "Yes, if the landlord also owned adjacent parking lots.",
             "No, unless temperatures exceeded 212 F.",
             "Yes, because the tenant paid full rent as consideration for punitive damages.",
             "No, because constructive eviction applies exclusively to residential apartments with fireplaces.",
             "Yes, because notice is unnecessary before claiming constructive eviction.",
             "No, because HVAC failures are covered by the Rule Against Perpetuities.",
         ], 0),
        ("law_v7_35", "Property",
         "A homeowner acquired adverse possession of a 2-foot border strip for 6 years in a state with a 10-year statutory period, then conveyed 'my house and lot' by quitclaim deed to a buyer who physically occupied the house AND the same 2-foot strip for 5 more years. Although the deed did not describe the 2-foot strip, can the buyer tack the homeowner's 6 years to satisfy the 10-year requirement?",
         [
             "Yes, under the majority rule, privity between successive adverse possessors exists when property is voluntarily transferred and possession of the adjacent disputed strip passes continuously with the main parcel.",
             "No, because tacking is completely prohibited unless the written deed explicitly lists the adversely held strip by survey coordinates.",
             "No, because quitclaim deeds never transfer enough privity for adverse possession tacking.",
             "Yes, even if the buyer violently ousted the homeowner without any conveyance or permission.",
             "No, because statutory periods restart to zero whenever real estate changes hands.",
             "Yes, solely if the buyer also paid double the property taxes on the neighbor's entire estate.",
             "No, because 2-foot strips are too narrow for adverse possession.",
             "Yes, only in race-recording jurisdictions.",
             "No, because constructive eviction interrupts adverse possession.",
             "Yes, solely if the original homeowner died intestate.",
         ], 0),
    ]
    out = [make_mcq_prompt(cat, q, opts, ans, pid) for pid, cat, q, opts, ans in items]
    assert len(out) == 35
    return out


def _biz_distractors(val: float, cands: list[float], fmt: str = "${:,.2f}") -> tuple[list[str], int]:
    """Build 10 strictly unique formatted options with correct val at index 0."""
    seen = set()
    opts = []
    def add_v(v):
        s = fmt.format(v)
        if s not in seen:
            seen.add(s)
            opts.append(s)
    add_v(val)
    for c in cands:
        if abs(c - val) > 1e-4 and c > -1e9:
            add_v(c)
        if len(opts) == 10:
            break
    step = max(abs(val) * 0.07, 1.25)
    k = 1
    while len(opts) < 10:
        sign = 1 if k % 2 else -1
        cand = val + sign * ((k + 1) // 2) * step
        if cand != val:
            add_v(cand)
        k += 1
    return opts[:10], 0


def build_business_25() -> list[dict]:
    out = []

    # 1-3: Tax & Net Income / Depreciation
    # B01: Progressive tax brackets on $68,000 taxable income: 10% first $12k, 20% next $30k ($12k-$42k), 30% above $42k
    t1 = 12000 * 0.10 + 30000 * 0.20 + (68000 - 42000) * 0.30  # 1200 + 6000 + 7800 = 15000
    opts, idx = _biz_distractors(t1, [68000 * 0.30, 68000 * 0.20, 1200 + 6000 + 68000 * 0.30, 13800, 16200, 14400, 15600, 12600, 18000], "${:,.0f}")
    out.append(make_mcq_prompt("Business", "A jurisdiction levies corporate income tax progressively: 10% on the first $12,000, 20% on income from $12,001 to $42,000, and 30% on income above $42,000. How much total tax does a firm pay on $68,000 of taxable income?", opts, idx, "biz_v7_01"))

    # B02: Auto/Asset purchase + tax + monthly payment or net amount financed
    # Equipment $24,000, 8% sales tax applied BEFORE $3,000 trade-in rebate, down payment $5,000 -> amount financed
    fin = 24000 * 1.08 - 3000 - 5000  # 25920 - 8000 = 17920
    opts, idx = _biz_distractors(fin, [(24000 - 3000) * 1.08 - 5000, (24000 - 5000) * 1.08 - 3000, 24000 * 1.08 - 3000, 19200, 16000, 18920, 16920, 17680, 18400], "${:,.0f}")
    out.append(make_mcq_prompt("Business", "A firm buys a machine listed at $24,000. An 8% sales tax applies to the list price prior to deducting a $3,000 manufacturer rebate, and the firm makes a $5,000 cash down payment. What balance remains to be financed?", opts, idx, "biz_v7_02"))

    # B03: Double-declining balance depreciation Year 2
    # Cost $50,000, salvage $5,000, life 5 years => SL rate = 20%, DDB rate = 40%. Yr1 dep = 50000*0.4 = 20000 (BV=30000); Yr2 dep = 30000*0.4 = 12000 (BV=18000).
    opts, idx = _biz_distractors(12000, [(50000-5000)*0.4, (30000-5000)*0.4, 9000, 10000, 18000, 20000, 8000, 11200, 14400], "${:,.0f}")
    out.append(make_mcq_prompt("Business", "An asset purchased on January 1 of Year 1 costs $50,000, has a $5,000 estimated salvage value, and a 5-year useful life. Using double-declining-balance depreciation, what is the depreciation expense in Year 2?", opts, idx, "biz_v7_03"))

    # 4-8: TVM / WACC / NPV / Bond / Option Binomial
    # B04: CAPM cost of equity + after-tax debt WACC
    # Re = rf + beta*(rm-rf) = 4% + 1.2*(9%-4%) = 10%. Rd_after = 6%*(1-0.25) = 4.5%. Weights 60% Eq, 40% Debt -> WACC = 0.6*10 + 0.4*4.5 = 6 + 1.8 = 7.8%
    opts, idx = _biz_distractors(7.80, [0.6*10 + 0.4*6, 0.4*10 + 0.6*4.5, 0.6*(4+1.2*9) + 0.4*4.5, 8.40, 7.20, 6.90, 9.10, 6.45, 8.15], "{:.2f}%")
    out.append(make_mcq_prompt("Business", "A firm is financed with 60% equity and 40% debt. The risk-free rate is 4.0%, expected market return is 9.0%, equity beta is 1.2, pre-tax cost of debt is 6.0%, and the corporate tax rate is 25%. What is the firm's weighted average cost of capital (WACC)?", opts, idx, "biz_v7_04"))

    # B05: NPV with 2 equal annual cash flows at 10%
    # CF0 = -10,000, CF1 = 6,050, CF2 = 6,050, r = 10% -> PV = 6050/1.1 + 6050/1.21 = 5500 + 5000 = 10500 => NPV = +500
    opts, idx = _biz_distractors(500.0, [2100.0, 1000.0, 6050/1.1 + 6050/1.1 - 10000, -500.0, 10500.0, 412.50, 625.0, 350.0, 750.0], "${:,.2f}")
    out.append(make_mcq_prompt("Business", "A project requires an immediate cash outlay of $10,000 and generates net cash inflows of $6,050 at the end of Year 1 and $6,050 at the end of Year 2. At a 10% annual discount rate, what is the project's net present value (NPV)?", opts, idx, "biz_v7_05"))

    # B06: 1-period Binomial Risk-Neutral Call Price
    # S0 = 100, u = 1.2 (Su=120), d = 0.8 (Sd=80), K = 105, gross R = 1.04 -> p = (1.04 - 0.8)/(1.2 - 0.8) = 0.24/0.4 = 0.6
    # Cu = 15, Cd = 0 -> C0 = (0.6*15)/1.04 = 9 / 1.04 = 8.6538 -> 8.65
    c0 = (0.6 * 15.0) / 1.04
    opts, idx = _biz_distractors(round(c0, 2), [9.00, 0.5*15/1.04, 0.4*15/1.04, 15/1.04, (0.6*20)/1.04, 7.50, 8.00, 9.36, 10.20], "${:.2f}")
    out.append(make_mcq_prompt("Business", "A non-dividend stock trades at $100 today. Over one period, it moves either to $120 or to $80. The gross risk-free return over the period is 1.04. What is the no-arbitrage price today (rounded to the nearest cent) of a European call option with strike $105?", opts, idx, "biz_v7_06"))

    # B07: Compounding / Continuous vs Annual Effective Rate
    # Nominal 12% compounded monthly -> EAR = (1.01)^12 - 1 = 0.126825 = 12.68%
    ear = ((1.01 ** 12) - 1.0) * 100.0
    opts, idx = _biz_distractors(round(ear, 2), [12.00, 12.36, 12.55, 12.75, 11.40, 13.10, 12.12, 12.82, 12.96], "{:.2f}%")
    out.append(make_mcq_prompt("Business", "A bank loan charges a stated nominal APR of 12.00% compounded monthly. What is the effective annual interest rate (EAR), rounded to two decimal places?", opts, idx, "biz_v7_07"))

    # B08: Zero-coupon bond YTM or coupon bond price
    # 2-year annual-pay $1,000 face bond, 6% coupon ($60), YTM 8% -> 60/1.08 + 1060/1.08^2 = 55.5556 + 908.7791 = 964.33
    bp = 60 / 1.08 + 1060 / (1.08 ** 2)
    opts, idx = _biz_distractors(round(bp, 2), [1000.00, 1037.82, 60/1.06 + 1060/1.06**2, 962.00, 958.45, 971.20, 945.10, 980.00, 951.30], "${:,.2f}")
    out.append(make_mcq_prompt("Business", "A $1,000 par-value bond pays an annual 6% coupon ($60 at end of Year 1 and Year 2) and matures in exactly 2 years. If market yield to maturity is 8% annually, what is the bond's current fair price?", opts, idx, "biz_v7_08"))

    # 9-14: Accounting (FIFO/LIFO, Breakeven, Variance, DuPont ROE, Current Ratio)
    # B09: FIFO vs LIFO COGS
    # Beg inv 100 @ $10, Buy1 200 @ $12, Buy2 150 @ $15. Sold 280 units. FIFO COGS = 100*10 + 180*12 = 1000 + 2160 = 3160. LIFO = 150*15 + 130*12 = 2250+1560 = 3810.
    opts, idx = _biz_distractors(3160, [3810, 280*15, 280*12, 100*10+180*15, 3450, 3280, 3040, 2950, 3600], "${:,.0f}")
    out.append(make_mcq_prompt("Business", "A retailer begins the month with 100 units costing $10 each, then purchases 200 units at $12 each and later 150 units at $15 each. Under periodic FIFO, if 280 units are sold, what is Cost of Goods Sold?", opts, idx, "biz_v7_09"))

    # B10: Break-even with target profit
    # Fixed costs $96,000, Price $40, Var cost $24 -> CM=$16. Target operating profit $32,000 -> (96000+32000)/16 = 8,000 units.
    opts, idx = _biz_distractors(8000, [96000//16, (96000+32000)//24, (96000+32000)//40, 6000, 7500, 8500, 9200, 4000, 10000], "{:,.0f} units")
    out.append(make_mcq_prompt("Business", "A manufacturer incurs $96,000 in monthly fixed costs, sells each unit for $40, and has $24 variable cost per unit. How many units must be sold per month to earn a target operating profit of $32,000?", opts, idx, "biz_v7_10"))

    # B11: DuPont ROE
    # Profit margin 8%, Asset turnover 1.5, Equity multiplier (Assets/Equity) 2.5 -> ROE = 0.08 * 1.5 * 2.5 = 30.0%
    opts, idx = _biz_distractors(30.0, [12.0, 20.0, 18.75, 24.0, 27.5, 32.5, 35.0, 15.0, 40.0], "{:.1f}%")
    out.append(make_mcq_prompt("Business", "Under DuPont analysis, a company has a net profit margin of 8.0%, total asset turnover of 1.5x, and an equity multiplier (total assets divided by total equity) of 2.5x. What is its return on equity (ROE)?", opts, idx, "biz_v7_11"))

    # B12: Labor efficiency variance
    # Standard: 2.5 hrs/unit @ $20/hr. Actual output 400 units used 1,080 hrs @ $19/hr.
    # Efficiency variance = SP * (AH - SH) = 20 * (1080 - 1000) = $1,600 unfavorable
    opts, idx = _biz_distractors(1600, [1520, 1080, 19*80, 1080*(20-19), 520, 2000, 1200, 1400, 1800], "${:,.0f} unfavorable")
    out.append(make_mcq_prompt("Business", "A factory's direct-labor standard is 2.5 hours per unit at $20 per hour. Producing 400 units actually required 1,080 hours at $19 per hour. What is the direct labor efficiency variance?", opts, idx, "biz_v7_12"))

    # B13: Working capital / inventory conversion cash flow
    # Net income $120,000, Depreciation $25,000, AR increased by $14,000 (-14k), Inventory decreased by $9,000 (+9k), AP increased by $6,000 (+6k).
    # OCF = 120 + 25 - 14 + 9 + 6 = 146,000
    opts, idx = _biz_distractors(146000, [120000+25000+14000-9000-6000, 145000, 134000, 158000, 121000, 140000, 152000, 128000, 162000], "${:,.0f}")
    out.append(make_mcq_prompt("Business", "A firm reports $120,000 net income and $25,000 depreciation expense. During the year, accounts receivable rose by $14,000, inventory fell by $9,000, and accounts payable increased by $6,000. Using the indirect method, what is operating cash flow?", opts, idx, "biz_v7_13"))

    # B14: Operating leverage degree
    # Sales $500k, VC $300k => CM $200k; Fixed Costs $120k => EBIT $80k. DOL = CM / EBIT = 200 / 80 = 2.50x
    opts, idx = _biz_distractors(2.50, [200/120, 500/80, 300/80, 2.00, 1.67, 3.00, 2.25, 1.80, 3.20], "{:.2f}x")
    out.append(make_mcq_prompt("Business", "A firm generates $500,000 in revenue, incurs $300,000 in variable costs and $120,000 in fixed operating costs. What is its degree of operating leverage (DOL) at this output level?", opts, idx, "biz_v7_14"))

    # 15-19: Economics (Elasticity, MR=MC, Opportunity Cost, CPI, Multiplier)
    # B15: Price elasticity via midpoint method: P rises $20 -> $24, Q drops 100 -> 80.
    # %dQ = (80-100)/90 = -20/90 = -2/9; %dP = (24-20)/22 = 4/22 = 2/11. e = (-2/9)/(2/11) = -11/9 = -1.22
    e_mid = (-20 / 90) / (4 / 22)
    opts, idx = _biz_distractors(round(abs(e_mid), 2), [abs((-20/100)/(4/20)), abs((-20/80)/(4/24)), round(9/11, 2), 1.00, 1.50, 0.90, 1.35, 1.15, 1.60], "{:.2f}")
    out.append(make_mcq_prompt("Business", "When the price of a ticket increases from $20 to $24, weekly tickets sold fall from 100 to 80. Using the midpoint (arc) elasticity formula, what is the price elasticity of demand in absolute magnitude (to two decimal places)?", opts, idx, "biz_v7_15"))

    # B16: Monopoly profit-maximizing Q where P = 100 - 2Q => MR = 100 - 4Q, MC = 20 -> 100 - 4Q = 20 -> Q = 20, P = 60, Profit (if FC=100) = 20*(60-20)-100 = 700
    opts, idx = _biz_distractors(700, [800, 600, 40*(40-20)-100, 500, 900, 750, 650, 850, 450], "${:,.0f}")
    out.append(make_mcq_prompt("Business", "A single-price monopolist faces inverse demand P = 100 - 2Q, constant marginal cost MC = $20 per unit, and $100 in fixed costs. What is the maximum economic profit the monopolist can earn?", opts, idx, "biz_v7_16"))

    # B17: Comparative advantage & gains from trade (conceptual 10-opt)
    out.append(make_mcq_prompt("Business",
        "Country X can produce either 40 laptops or 80 bicycles per week. Country Y can produce either 15 laptops or 60 bicycles per week. Which country has the comparative advantage in laptops and what is the acceptable range of trade terms?",
        [
            "Country X has comparative advantage in laptops (costing 2 bicycles vs Y's 4 bicycles), so mutually beneficial trade occurs at any rate strictly between 2 and 4 bicycles per laptop.",
            "Country Y has comparative advantage in laptops (costing 0.25 bicycles vs X's 0.5 bicycles), trading between 0.25 and 0.5 bicycles per laptop.",
            "Neither country can gain from trade because Country X has an absolute advantage in both goods.",
            "Country X has comparative advantage in bicycles because 80 > 60.",
            "Trade only benefits both countries at exactly 1 bicycle per laptop.",
            "Country Y should specialize exclusively in laptops and export them to X at 5 bicycles per laptop.",
            "Trade occurs between 15 and 40 bicycles per laptop.",
            "Country X loses from trade whenever its absolute productivity exceeds Y's.",
            "Both countries maximize output by devoting 50% of labor to each good in autarky.",
            "Trade fails unless both countries equalize absolute hourly wages first.",
        ], 0, "biz_v7_17"))

    # B18: CPI inflation with fixed basket (4 apples + 2 loaves)
    # Year1: apples=$1.50, bread=$3.00 => cost=4*1.5+2*3 = 6+6=$12. Year2: apples=$2.25, bread=$3.75 => cost=9+7.50=$16.50. Inflation = (16.5-12)/12 = 37.5%
    opts, idx = _biz_distractors(37.5, [25.0, 50.0, 33.3, 27.3, 30.0, 40.0, 42.5, 35.0, 45.0], "{:.1f}%")
    out.append(make_mcq_prompt("Business", "A consumer price basket consists strictly of 4 apples and 2 loaves of bread. In Year 1, apples cost $1.50 and bread costs $3.00. In Year 2, apples cost $2.25 and bread costs $3.75. What is the Year-2 CPI inflation rate?", opts, idx, "biz_v7_18"))

    # B19: Simple Keynesian spending multiplier with MPC=0.75 and lump-sum tax vs govt spending
    # Increase government purchases by $40B and taxes by $40B (balanced budget) -> dY = 40 * (1/(1-0.75)) - 40 * (0.75/(1-0.75)) = 160 - 120 = +40B
    opts, idx = _biz_distractors(40, [160, 120, 0, 80, 30, 100, 60, 200, 20], "${:,.0f} billion")
    out.append(make_mcq_prompt("Business", "In a closed economy without income-induced taxes, the marginal propensity to consume (MPC) is 0.75. If the government simultaneously raises government purchases by $40 billion and lump-sum taxes by $40 billion, by how much does equilibrium GDP increase?", opts, idx, "biz_v7_19"))

    # 20-25: Corporate/Marketing/Operations concepts & quantitative ratios
    # B20: EOQ (Economic Order Quantity) = sqrt(2*D*S/H)
    # D = 3,200 units/yr, Ordering cost S = $45, Holding cost H = $4/unit/yr -> sqrt(2*3200*45 / 4) = sqrt(72000) wait choose clean square!
    # D = 5,000, S = $36, H = $4 -> sqrt(2*5000*36/4) = sqrt(90000) = 300!
    opts, idx = _biz_distractors(300, [150, 212, 424, 600, 250, 350, 400, 180, 450], "{:,.0f} units")
    out.append(make_mcq_prompt("Business", "A distributor sells 5,000 units annually at a steady rate. Each order incurs a fixed setup cost of $36, and annual holding cost is $4 per unit. What is the Economic Order Quantity (EOQ)?", opts, idx, "biz_v7_20"))

    # B21: Quick Ratio vs Current Ratio
    # Cash $30k, Marketable Sec $20k, AR $50k, Inventory $80k, Prepaid $20k; Current Liab $80k. Quick = (30+20+50)/80 = 100/80 = 1.25
    opts, idx = _biz_distractors(1.25, [200/80, 180/80, (30+50)/80, 1.50, 1.00, 2.25, 1.10, 1.40, 0.90], "{:.2f}")
    out.append(make_mcq_prompt("Business", "A balance sheet shows $30,000 cash, $20,000 marketable securities, $50,000 accounts receivable, $80,000 inventory, $20,000 prepaid expenses, and $80,000 in current liabilities. What is the firm's quick (acid-test) ratio?", opts, idx, "biz_v7_21"))

    # B22: Inventory Turnover Days = 365 / (COGS / AvgInv)
    # COGS = $730,000, Avg Inv = $91,250? Too exact, use COGS = $730,000, Beg Inv $80,000, End Inv $120,000 => AvgInv = $100,000 => Turnover = 7.3x => DIO = 365 / 7.3 = 50.0 days
    opts, idx = _biz_distractors(50.0, [365/(730/80), 365/(730/120), 365/(730/200), 60.0, 45.0, 40.0, 55.0, 73.0, 36.5], "{:.1f} days")
    out.append(make_mcq_prompt("Business", "A firm reports Cost of Goods Sold of $730,000 for a 365-day year, beginning inventory of $80,000, and ending inventory of $120,000. What is its average days inventory outstanding (DIO)?", opts, idx, "biz_v7_22"))

    # B23: Portfolio variance with negative correlation
    # wA=0.5 (sigmaA=20%), wB=0.5 (sigmaB=20%), rho=-0.5 -> var = 0.25*400 + 0.25*400 + 2*0.25*(-0.5)*20*20 = 100 + 100 - 100 = 100 => sigma_p = 10.0%
    opts, idx = _biz_distractors(10.0, [20.0, 14.1, 0.0, 17.3, 12.2, 8.5, 15.0, 22.4, 5.0], "{:.1f}%")
    out.append(make_mcq_prompt("Business", "An investor puts 50% in Stock A (standard deviation 20%) and 50% in Stock B (standard deviation 20%). The correlation between A and B is -0.50. What is the standard deviation of the combined portfolio?", opts, idx, "biz_v7_23"))

    # B24: Effective annual salary vs simple discount vs trade credit APR
    # Trade credit terms 2/10, net 40 (30 extra days): cost for 30 days = 2/98 => EAR = (1 + 2/98)^(365/30) - 1 = 27.86%, approximate APR = (2/98)*(365/30) = 24.83%
    apr = (2 / 98) * (365 / 30) * 100.0
    opts, idx = _biz_distractors(round(apr, 2), [round((2/100)*(365/30)*100, 2), round((2/98)*(365/40)*100, 2), round(((1+2/98)**(365/30)-1)*100, 2), 20.00, 18.62, 22.40, 26.50, 29.10, 15.20], "{:.2f}%")
    out.append(make_mcq_prompt("Business", "A supplier offers trade credit terms of 2/10, net 40 on a 365-day year. Assuming no compounding (simple annualized percentage cost), what is the approximate annual cost of foregoing the cash discount and paying on day 40?", opts, idx, "biz_v7_24"))

    # B25: Organizational culture / Porter Five Forces conceptual (10-opt)
    out.append(make_mcq_prompt("Business",
        "Under Porter's Five Forces framework, which structural condition MOST directly weakens the bargaining power of suppliers to a manufacturing industry?",
        [
            "Numerous competing suppliers sell undifferentiated commodity inputs that the buyer can switch among at negligible switching cost.",
            "The supplier industry is a tight oligopoly protected by exclusive patents.",
            "The buying industry accounts for less than 1% of the suppliers' total annual revenue.",
            "Suppliers pose a credible, low-cost threat of forward vertical integration into manufacturing.",
            "The supplier's input drives 70% of the end product's functional differentiation and quality.",
            "Switching inputs requires completely retooling the buyer's assembly plants over 18 months.",
            "No close substitute inputs exist anywhere in global markets.",
            "Buyers face strict regulatory mandates requiring single-source certification from one vendor.",
            "Suppliers organize an enforceable minimum-price export cartel.",
            "Buyer margins are insensitive to raw-material price spikes due to captive customers.",
        ], 0, "biz_v7_25"))

    assert len(out) == 25
    return out


def build_stem_20() -> list[dict]:
    out = []

    # 10 verified quantitative STEM/CS/Biostat MCQs + 10 conceptual STEM/Medicine/CS MCQs
    # S01: Bayesian Positive Predictive Value (PPV)
    # Prev = 0.02, Sens = 0.90, Spec = 0.95 (FPR = 0.05) -> TP = 0.02*0.9 = 0.018; FP = 0.98*0.05 = 0.049 -> PPV = 0.018 / 0.067 = 26.87%
    ppv = (0.02 * 0.90) / (0.02 * 0.90 + 0.98 * 0.05) * 100.0
    opts, idx = _biz_distractors(round(ppv, 1), [90.0, 95.0, 45.0, 18.0, 32.5, 22.4, 38.2, 62.0, 12.5], "{:.1f}%")
    out.append(make_mcq_prompt("Health & Biostatistics", "A screening test for a rare condition (prevalence 2.0%) has 90.0% sensitivity and 95.0% specificity. If a randomly screened person tests positive, what is the probability (positive predictive value) that they truly have the condition?", opts, idx, "stem_v7_01"))

    # S02: Amdahl's Law
    # 75% parallelizable, infinite processors or 5x speedup on parallel part: S = 1 / (0.25 + 0.75/5) = 1 / (0.25 + 0.15) = 1 / 0.40 = 2.50x
    opts, idx = _biz_distractors(2.50, [5.00, 3.75, 4.00, 1.67, 2.00, 3.00, 2.85, 3.33, 1.80], "{:.2f}x")
    out.append(make_mcq_prompt("Computer Science", "Suppose 75% of a program's execution time can be accelerated 5-fold on a vector unit while the remaining 25% stays completely serial. According to Amdahl's Law, what is the overall program speedup?", opts, idx, "stem_v7_02"))

    # S03: Physics — Kinematic projectile time / max height
    # Ball thrown straight up at v0 = 30 m/s (g = 10 m/s^2) from 40 m cliff -> height y(t) = 40 + 30t - 5t^2 = 0 => t^2 - 6t - 8 = 0 -> choose clean!
    # Wait: h0 = 35 m, v0 = 30 m/s, g = 10 -> 35 + 30t - 5t^2 = 0 -> t^2 - 6t - 7 = 0 -> (t-7)(t+1)=0 => t = 7.0 s
    opts, idx = _biz_distractors(7.0, [6.0, 3.5, 4.5, 5.0, 8.0, 6.5, 9.0, 10.0, 5.5], "{:.1f} s")
    out.append(make_mcq_prompt("Physics", "A stone is launched vertically upward at 30 m/s from the edge of a 35 m tall cliff. Taking g = 10 m/s^2 upward-negative and neglecting air resistance, how many seconds elapse until the stone strikes the ground below?", opts, idx, "stem_v7_03"))

    # S04: Chemistry — Henderson-Hasselbalch pH
    # Weak acid pKa = 4.76, [A-] = 0.20 M, [HA] = 0.20 M? Make ratio 10:1 -> log10(2.0 / 0.2) = 1.0 -> pH = 4.76 + 1.0 = 5.76
    opts, idx = _biz_distractors(5.76, [4.76, 3.76, 6.76, 5.06, 4.46, 5.46, 6.06, 7.00, 4.20], "pH {:.2f}")
    out.append(make_mcq_prompt("Chemistry", "A buffer solution is prepared with 0.20 M acetic acid (pKa = 4.76) and 2.00 M sodium acetate. Using the Henderson-Hasselbalch equation, what is the approximate pH of the buffer?", opts, idx, "stem_v7_04"))

    # S05: Master Theorem recurrence T(n) = 4 T(n/2) + n^2 -> n^2 log n
    out.append(make_mcq_prompt("Computer Science",
        "Using the Master Theorem, what is the tight asymptotic bound for the recurrence T(n) = 4 T(n/2) + n^2 with T(1) = 1?",
        [
            "Theta(n^2 log n)",
            "Theta(n^2)",
            "Theta(n^3)",
            "Theta(n log n)",
            "Theta(n)",
            "Theta(n^2 (log n)^2)",
            "Theta(log n)",
            "Theta(n^(log_2 3))",
            "Theta(2^n)",
            "Theta(n^4)",
        ], 0, "stem_v7_05"))

    # S06: Radioactive half-life
    # t_1/2 = 6 hours. Initial 160 mg; after 24 hours (4 half-lives) -> 160 / 16 = 10.0 mg
    opts, idx = _biz_distractors(10.0, [40.0, 20.0, 5.0, 80.0, 15.0, 12.5, 2.5, 30.0, 16.0], "{:.1f} mg")
    out.append(make_mcq_prompt("Chemistry", "A medical isotope has a radioactive half-life of 6 hours. If an initial sample has mass 160 mg, how much undecayed isotope remains after 24 hours?", opts, idx, "stem_v7_06"))

    # S07: Genetics — Hardy-Weinberg carrier frequency
    # Autosomal recessive disease prevalence q^2 = 1/2500 => q = 1/50 = 0.02, p = 0.98 => 2pq = 2*0.98*0.02 = 0.0392 = 3.92%
    opts, idx = _biz_distractors(3.92, [0.04, 2.00, 1.96, 4.00, 7.84, 0.20, 5.00, 2.50, 9.80], "{:.2f}%")
    out.append(make_mcq_prompt("Biology", "In a large population in Hardy-Weinberg equilibrium, an autosomal recessive disorder affects 1 in 2,500 individuals (q^2 = 0.0004). Approximately what percentage of the population are unaffected heterozygous carriers?", opts, idx, "stem_v7_07"))

    # S08: Electrical circuits — Equivalent resistance + Ohm's law
    # Two resistors 6 ohm and 3 ohm in parallel (= 2 ohm) in series with a 4 ohm resistor (= 6 ohm total) across 24 V -> I = 24 / 6 = 4.0 A
    opts, idx = _biz_distractors(4.0, [24/(6+3+4), 24/2.0, 2.0, 6.0, 8.0, 3.0, 1.5, 5.0, 12.0], "{:.1f} A")
    out.append(make_mcq_prompt("Physics", "A 6-ohm resistor and a 3-ohm resistor are connected in parallel, and that combination is placed in series with a 4-ohm resistor across an ideal 24 V battery. What total current flows from the battery?", opts, idx, "stem_v7_08"))

    # S09: Michaelis-Menten rate at [S] = 3 Km
    # v = Vmax * S / (Km + S) = 120 * 3Km / (4Km) = 90 uM/min
    opts, idx = _biz_distractors(90.0, [60.0, 40.0, 80.0, 30.0, 100.0, 75.0, 45.0, 108.0, 36.0], "{:.0f} uM/min")
    out.append(make_mcq_prompt("Biology", "An enzyme following Michaelis-Menten kinetics has Vmax = 120 uM/min and Km = 5 mM. What is the initial reaction velocity when substrate concentration is 15 mM?", opts, idx, "stem_v7_09"))

    # S10: Discrete Math / Graph edges (handshaking + tree)
    # A simple connected graph has 12 vertices and 3 cycles? Simpler: sum of degrees = 48 in a simple graph -> edges = 24; or number of edges in complete bipartite K_{5,7} = 35
    # Wait: Number of edges in a simple graph whose 10 vertices have degrees (4,4,4,3,3,3,3,2,2,2) -> sum=30 => 15 edges
    opts, idx = _biz_distractors(15, [30, 10, 20, 45, 14, 16, 12, 18, 25], "{:.0f}")
    out.append(make_mcq_prompt("Computer Science", "How many edges does an undirected simple graph have if it contains 10 vertices consisting of two vertices of degree 5, two of degree 4, three of degree 3, and three of degree 1?", opts, idx, "stem_v7_10"))

    # 10 Conceptual STEM / CS / Medicine MCQs
    out.extend([
        make_mcq_prompt("Pharmacology",
            "A patient receiving warfarin for atrial fibrillation starts taking rifampin for latent tuberculosis. How does rifampin alter warfarin metabolism and anticoagulation status?",
            [
                "Rifampin strongly induces hepatic CYP450 enzymes, accelerating warfarin clearance and decreasing the INR (raising thrombosis risk unless warfarin dose is increased).",
                "Rifampin strongly inhibits CYP2C9, causing warfarin toxicity and severe hemorrhage.",
                "Rifampin competes at vitamin K epoxide reductase to double warfarin's half-life directly.",
                "Rifampin chelates warfarin inside the gastric lumen only with dairy products.",
                "Rifampin blocks renal tubular secretion of unchanged warfarin.",
                "Rifampin converts warfarin directly into heparin sulfate.",
                "Rifampin reduces platelet aggregation irreversibly via COX-1 acetylation.",
                "Rifampin suppresses intestinal P-glycoprotein without affecting liver enzymes.",
                "Rifampin has zero pharmacokinetic interaction with oral anticoagulants.",
                "Rifampin induces bradykinin buildup in pulmonary capillaries.",
            ], 0, "stem_v7_11"),
        make_mcq_prompt("Physiology",
            "Under acute metabolic alkalosis with compensatory hypoventilation, how do arterial pH, PaCO2, and serum HCO3- typically appear before full normalization?",
            [
                "Elevated pH, elevated HCO3- (primary rise), and elevated PaCO2 (compensatory hypoventilation).",
                "Decreased pH, decreased HCO3-, and decreased PaCO2.",
                "Elevated pH, decreased HCO3-, and decreased PaCO2.",
                "Elevated pH, elevated HCO3-, and decreased PaCO2 (hyperventilation).",
                "Normal pH with decreased HCO3- and normal PaCO2.",
                "Decreased pH, elevated HCO3-, and elevated PaCO2.",
                "Elevated pH with zero change in either PaCO2 or HCO3-.",
                "Decreased pH, normal HCO3-, and decreased PaCO2.",
                "Elevated PaCO2 paired with elevated Cl- and acidemia.",
                "Complete suppression of aldosterone driving severe metabolic acidosis.",
            ], 0, "stem_v7_12"),
        make_mcq_prompt("Computer Science",
            "In a 5-stage classic RISC pipeline (IF, ID, EX, MEM, WB) with full ALU-to-ALU forwarding, which hazard STILL forces a 1-cycle stall bubble before the dependent consumer instruction?",
            [
                "A load-use hazard where an instruction immediately following a LW (load word) reads the loaded register in EX before MEM completes.",
                "An ADD instruction immediately followed by a SUB reading ADD's destination register.",
                "Two independent MUL instructions separated by four NOPs.",
                "A structural hazard between WB and IF on completely separate instruction and data memories.",
                "Register-file read-after-write when ID reads in the second half-cycle and WB writes in the first half-cycle.",
                "Two consecutive register-to-register XOR instructions writing to different registers.",
                "An integer comparison writing to r1 followed three instructions later by an ADD reading r1.",
                "Static branch prediction when the branch is always correctly predicted untaken.",
                "Writing to register x0 (hardwired zero).",
                "An ALU output consumed in WB rather than IF.",
            ], 0, "stem_v7_13"),
        make_mcq_prompt("Chemistry",
            "Which change ALWAYS shifts an endothermic gas-phase chemical equilibrium N2O4(g) <-> 2 NO2(g) (Delta H > 0) toward the products (more NO2)?",
            [
                "Raising the temperature while holding container volume constant.",
                "Compressing the container volume (increasing total pressure) at constant temperature.",
                "Adding an inert gas (argon) at constant volume and constant temperature.",
                "Introducing a powdered platinum catalyst at fixed temperature and volume.",
                "Cooling the reaction vessel in an ice bath at constant pressure.",
                "Injecting additional NO2 gas while maintaining fixed volume.",
                "Doubling both forward and reverse rate constants equally.",
                "Increasing external hydrostatic pressure without changing partial pressures.",
                "Replacing the glass flask with a stainless-steel flask of identical volume.",
                "Allowing the system to sit undisturbed at standard equilibrium.",
            ], 0, "stem_v7_14"),
        make_mcq_prompt("Biology",
            "During eukaryotic DNA replication, why is the lagging strand synthesized discontinuously as Okazaki fragments while the leading strand is synthesized continuously?",
            [
                "DNA polymerases catalyze phosphodiester bond formation strictly in the 5'-to-3' direction, so the antiparallel template running 5'-to-3' toward the fork must be copied in backward short segments.",
                "RNA primase cannot bind to the leading-strand template.",
                "DNA helicase unwinds only one strand of the double helix at a time.",
                "DNA polymerase delta lacks proof-reading exonuclease activity on continuous strands.",
                "Telomerase cuts the lagging strand after every 150 bases.",
                "DNA ligase joins leading-strand nucleotides only during mitosis.",
                "Topoisomerase blocks continuous synthesis on alternating chromosomes.",
                "Okazaki fragments are composed solely of uracil rather than thymine.",
                "The lagging template uses 3'-to-5' polymerization at double speed.",
                "Leading-strand synthesis requires no free 3'-OH primer.",
            ], 0, "stem_v7_15"),
        make_mcq_prompt("Physics",
            "An ideal monatomic gas undergoes a quasi-static isothermal expansion at temperature T, doubling its volume from V to 2V. Which statement holds for the first law of thermodynamics (Delta U = Q - W)?",
            [
                "Internal energy change Delta U is zero, so positive work done by the gas (W = nRT ln 2) equals heat absorbed by the gas (Q = W > 0).",
                "No heat enters the gas (Q = 0), so internal energy drops by nRT ln 2.",
                "Both heat absorbed and work done are zero because temperature is constant.",
                "Work done is zero and pressure doubles.",
                "Internal energy doubles while entropy stays constant.",
                "Heat flows out of the gas (Q < 0) while work is done on the gas.",
                "Delta U equals (3/2) nRT while W = 0.",
                "Entropy decreases because the gas molecules become more spread out.",
                "Specific heat capacity at constant volume becomes negative.",
                "Pressure remains strictly constant throughout isothermal expansion.",
            ], 0, "stem_v7_16"),
        make_mcq_prompt("Computer Science",
            "In relational databases supporting Snapshot Isolation (SI), why can two concurrent transactions still violate full serializability despite never seeing dirty reads, non-repeatable reads, or phantoms on single keys?",
            [
                "Write skew: two concurrent transactions read an overlapping snapshot premise and update disjoint rows so each passes individually while their combined state violates a multi-row invariant.",
                "Snapshot Isolation drops all B-tree indexes during reads.",
                "Two-phase locking holds read locks indefinitely until server reboot.",
                "Every SELECT inside Snapshot Isolation executes outside any transaction ID.",
                "Write-ahead logging loses committed writes when pages are read-only.",
                "B+ trees allow duplicate primary keys under Snapshot Isolation.",
                "Snapshot Isolation forbids single-row primary key updates.",
                "Phantom reads only occur when zero concurrent transactions exist.",
                "Snapshot Isolation automatically enforces Serializable conflict graphs on every read.",
                "Foreign keys invert into read-uncommitted isolation automatically.",
            ], 0, "stem_v7_17"),
        make_mcq_prompt("Medicine",
            "Which electrocardiogram (ECG) and clinical pattern is MOST characteristic of hyperkalemia as serum potassium climbs above 7.0 mEq/L?",
            [
                "Tall, narrow peaked T waves progressing to PR prolongation, flattened P waves, and widened QRS complexes risking sine-wave ventricular fibrillation.",
                "Flattened T waves with prominent U waves and ST depression.",
                "Isolated shortened QT interval with delta waves.",
                "Diffuse concave ST elevations with PR segment elevation in aVR.",
                "Classic sawtooth atrial flutter waves at 300 bpm with narrow QRS.",
                "Isolated right-axis deviation with S1Q3T3 pattern.",
                "Normal sinus rhythm with hyperacute ST depression limited to V1.",
                "Complete absence of T waves below 0.1 mV with Osborn J waves.",
                "Alternating narrow-complex Wenckebach pause every 3rd beat.",
                "Low-voltage QRS complexes solely due to hypocalcemia.",
            ], 0, "stem_v7_18"),
        make_mcq_prompt("Psychology & Statistics",
            "In null-hypothesis significance testing, what specifically happens to the probability of a Type II error (beta) and statistical power (1 - beta) when sample size n increases substantially while alpha, true effect size, and population variance stay fixed?",
            [
                "Standard error shrinks as 1/sqrt(n), so Type II error probability beta decreases and statistical power (1 - beta) increases.",
                "Type II error beta increases proportionally to sqrt(n) while power drops.",
                "Both Type I error alpha and Type II error beta drop to zero automatically even if alpha is fixed at 0.05.",
                "Statistical power stays strictly constant unless the null distribution changes.",
                "Increasing n increases p-values for every fixed nonzero effect.",
                "Population variance scales up with n, canceling any gain in power.",
                "Type II error becomes identical to alpha/2.",
                "Power decreases whenever true effect size is nonzero.",
                "Sample size alters only Type I error alpha while leaving beta untouched.",
                "Increasing n eliminates measurement bias from non-random sampling automatically.",
            ], 0, "stem_v7_19"),
        make_mcq_prompt("Engineering",
            "For an incompressible Newtonian fluid in steady laminar Poiseuille flow through a rigid cylindrical pipe, if the pipe radius r is halved while pressure drop Delta P, length L, and viscosity remain unchanged, by what factor does volumetric flow rate Q change?",
            [
                "Q decreases by a factor of 16 (becomes 1/16 of its original flow rate), since Q is proportional to r^4.",
                "Q decreases by a factor of 2 (becomes 1/2).",
                "Q decreases by a factor of 4 (becomes 1/4).",
                "Q decreases by a factor of 8 (becomes 1/8).",
                "Q increases by a factor of 4 because velocity rises.",
                "Q remains completely constant under continuity.",
                "Q decreases by a factor of 32.",
                "Q changes in proportion to sqrt(r).",
                "Q becomes turbulent immediately regardless of viscosity.",
                "Q depends only on pipe length and never on radius.",
            ], 0, "stem_v7_20"),
    ])
    assert len(out) == 20
    return out


def main() -> None:
    tok = load_qwen4_tokenizer(HF_DIR)
    forbid = load_forbidden(tok)
    all_mcq = build_law_35() + build_business_25() + build_stem_20()
    clean = []
    dropped = 0
    for it in all_mcq:
        ids = tok.encode(it["q"], add_special_tokens=False)
        if (ngrams(ids, 12) & forbid["ng12"]) or (ngrams(ids, 16) & forbid["ng16"]):
            dropped += 1
            print(f"[LEAK DROPPED] {it['id']}: {it['q'][:120]}")
            continue
        clean.append(it)
    print(f"[audit TrackQ_mcq] total={len(all_mcq)} clean={len(clean)} dropped_leak={dropped}")
    assert dropped == 0, f"Track Q had {dropped} unexpected leak collisions!"
    with open(f"{V7_DIR}/v7_prompts_mcq.jsonl", "w", encoding="utf-8") as f:
        for r in clean:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(clean)} MCQ prompts -> {V7_DIR}/v7_prompts_mcq.jsonl")


if __name__ == "__main__":
    main()
