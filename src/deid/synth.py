"""Synthetic clinical data with gold PHI annotations.

Real PHI must never be used for development. This module creates:
  * a patient table (direct identifiers + quasi-identifiers)
  * clinical notes generated from those patients, with gold PHI spans
  * gold "key fields" (diagnoses, medications+doses, labs) for the utility check
  * page images rendered from the notes, with gold word bounding boxes

Notes are written in JSONL: {"id", "patient_id", "text", "spans": [...], "key_fields": [...]}
You can replace this with a real annotated corpus (e.g. n2c2/i2b2 2014) in the same format.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path


MEDICATIONS = [
    "metformin", "lisinopril", "atorvastatin", "amlodipine", "metoprolol", "furosemide",
    "warfarin", "apixaban", "insulin glargine", "levothyroxine", "omeprazole", "gabapentin",
    "prednisone", "albuterol", "aspirin", "clopidogrel", "sertraline", "losartan",
    "hydrochlorothiazide", "pantoprazole", "Lasix", "Eliquis", "Coumadin", "Lipitor",
    "Zoloft", "Norvasc", "Keppra", "vancomycin", "ceftriaxone", "heparin",
]
DOSE_UNITS = ["mg", "mcg", "units"]
DIAGNOSES = [
    "type 2 diabetes mellitus", "hypertension", "congestive heart failure",
    "atrial fibrillation", "chronic kidney disease", "community-acquired pneumonia",
    "COPD exacerbation", "acute kidney injury", "urinary tract infection", "cellulitis",
    "major depressive disorder", "hypothyroidism", "GERD", "osteoarthritis",
    "sepsis", "deep vein thrombosis", "asthma", "hyperlipidemia", "anemia", "stroke",
]
LABS = ["hemoglobin", "creatinine", "potassium", "sodium", "HbA1c", "WBC",
        "glucose", "BNP", "troponin", "INR"]
LAB_RANGES = {"hemoglobin": (7, 16, 1), "creatinine": (0.5, 4.5, 1), "potassium": (3.0, 6.0, 1),
              "sodium": (128, 148, 0), "HbA1c": (5.0, 12.0, 1), "WBC": (3, 22, 1),
              "glucose": (70, 380, 0), "BNP": (40, 2400, 0), "troponin": (0.01, 2.5, 2),
              "INR": (0.9, 4.5, 1)}

ZIP3_POOL = ["021", "100", "112", "191", "200", "303", "331", "441", "482", "554",
             "606", "631", "752", "770", "802", "850", "900", "941", "981", "972"]
STATES = ["MA", "NY", "NY", "PA", "DC", "GA", "FL", "OH", "MI", "MN",
          "IL", "MO", "TX", "TX", "CO", "AZ", "CA", "CA", "WA", "OR"]
RELATIONS = ["wife", "husband", "daughter", "son", "sister", "brother", "mother"]
TITLES_M, TITLES_F = ["Mr."], ["Mrs.", "Ms."]
CREDENTIALS = ["MD", "M.D.", "DO", "NP", "PA-C", "RN"]


@dataclass
class Patient:
    pid: str
    first: str
    last: str
    gender: str
    dob: date
    admit: date
    discharge: date
    street: str
    city: str
    state: str
    zip: str
    phone: str
    email: str
    ssn: str
    mrn: str
    account: str
    member_id: str
    hospital: str
    attending: tuple
    pcp: tuple
    contact: tuple
    contact_rel: str
    contact_phone: str

    @property
    def age(self) -> int:
        a = self.admit.year - self.dob.year
        if (self.admit.month, self.admit.day) < (self.dob.month, self.dob.day):
            a -= 1
        return a

    def to_row(self) -> dict:
        return {"patient_id": self.pid, "first": self.first, "last": self.last,
                "gender": self.gender, "dob": self.dob.isoformat(),
                "admit_date": self.admit.isoformat(), "age": self.age, "zip": self.zip,
                "city": self.city, "state": self.state, "ssn": self.ssn, "mrn": self.mrn}


class _Builder:
    """Concatenate text pieces while recording gold PHI span offsets."""

    def __init__(self):
        self.parts: list[str] = []
        self.spans: list[dict] = []
        self.n = 0

    def add(self, text: str, label: str | None = None):
        if label:
            self.spans.append({"start": self.n, "end": self.n + len(text), "label": label, "text": text})
        self.parts.append(text)
        self.n += len(text)
        return self

    @property
    def text(self) -> str:
        return "".join(self.parts)


def _fmt_date(d: date, rng: random.Random, with_year=True) -> str:
    months = ["January", "February", "March", "April", "May", "June", "July",
              "August", "September", "October", "November", "December"]
    if not with_year:
        return rng.choice([f"{d.month}/{d.day}", f"{months[d.month-1]} {d.day}"])
    return rng.choice([
        f"{d.month:02d}/{d.day:02d}/{d.year}", f"{d.month}/{d.day}/{d.year}",
        f"{d.month}/{d.day}/{d.year % 100:02d}", d.isoformat(),
        f"{months[d.month-1]} {d.day}, {d.year}", f"{months[d.month-1][:3]} {d.day}, {d.year}",
        f"{d.day} {months[d.month-1]} {d.year}",
    ])


def make_patients(n: int, seed: int = 7) -> list[Patient]:
    from faker import Faker
    fake = Faker("en_US")
    Faker.seed(seed)
    rng = random.Random(seed)
    pts = []
    for i in range(n):
        gender = rng.choice(["M", "F"])
        first = fake.first_name_male() if gender == "M" else fake.first_name_female()
        last = fake.last_name()
        # ~6% of patients are over 89 so the AGE category is exercised
        age = rng.randint(90, 101) if rng.random() < 0.06 else rng.randint(18, 89)
        admit = date(2022, 1, 1) + timedelta(days=rng.randint(0, 3 * 365))
        dob = admit - timedelta(days=age * 365 + rng.randint(1, 360))
        zi = rng.randrange(len(ZIP3_POOL))
        zip5 = ZIP3_POOL[zi] + f"{rng.randint(0, 99):02d}"
        hosp = rng.choice([f"{fake.last_name()} Memorial Hospital", f"{fake.city()} Medical Center",
                           f"St. {fake.first_name()} Hospital", f"{fake.last_name()} Regional Medical Center"])
        att = (fake.first_name(), fake.last_name())
        pcp = (fake.first_name(), fake.last_name())
        con = (fake.first_name(), last if rng.random() < 0.6 else fake.last_name())
        pts.append(Patient(
            pid=f"P{i:05d}", first=first, last=last, gender=gender, dob=dob, admit=admit,
            discharge=admit + timedelta(days=rng.randint(1, 12)),
            street=fake.street_address(), city=fake.city(), state=STATES[zi], zip=zip5,
            phone=rng.choice([f"({rng.randint(201,989)}) {rng.randint(200,999)}-{rng.randint(0,9999):04d}",
                              f"{rng.randint(201,989)}-{rng.randint(200,999)}-{rng.randint(0,9999):04d}"]),
            email=f"{first.lower()}.{last.lower()}{rng.randint(1,99)}@{rng.choice(['gmail.com','yahoo.com','outlook.com'])}",
            ssn=f"{rng.randint(100,665)}-{rng.randint(10,99)}-{rng.randint(1000,9999)}",
            mrn=f"{rng.randint(1000000, 9999999)}", account=f"{rng.randint(10000000, 99999999)}",
            member_id=f"{rng.choice('ABCHKMUW')}{rng.choice('ABCHKMUW')}{rng.randint(100000000, 999999999)}",
            hospital=hosp, attending=att, pcp=pcp, contact=con, contact_rel=rng.choice(RELATIONS),
            contact_phone=f"{rng.randint(201,989)}-{rng.randint(200,999)}-{rng.randint(0,9999):04d}",
        ))
    return pts


def make_note(p: Patient, rng: random.Random, doc_id: str) -> dict:
    b = _Builder()
    key_fields: list[list[str]] = []
    title = rng.choice(TITLES_M if p.gender == "M" else TITLES_F)
    cred = rng.choice(CREDENTIALS[:3])
    full = f"{p.first} {p.last}"

    # ---------- header ----------
    b.add("DISCHARGE SUMMARY\n")
    b.add("Facility: ").add(p.hospital, "HOSPITAL").add("\n")
    if rng.random() < 0.5:
        b.add("Patient: ").add(full, "PERSON")
    else:
        b.add("Patient Name: ").add(f"{p.last.upper()}, {p.first}", "PERSON")
    b.add("    MRN: ").add(p.mrn, "MRN").add("\n")
    b.add("DOB: ").add(_fmt_date(p.dob, rng), "DATE")
    b.add("    Sex: ").add(p.gender).add("    SSN: ").add(p.ssn, "SSN").add("\n")
    b.add("Account #: ").add(p.account, "ID").add("    Insurance Member ID: ").add(p.member_id, "ID").add("\n")
    b.add("Address: ").add(p.street, "ADDRESS").add(", ").add(p.city, "LOCATION")
    b.add(f", {p.state} ").add(p.zip, "ZIP").add("\n")
    b.add("Phone: ").add(p.phone, "PHONE").add("    Email: ").add(p.email, "EMAIL").add("\n")
    b.add("Admission Date: ").add(_fmt_date(p.admit, rng), "DATE")
    b.add("    Discharge Date: ").add(_fmt_date(p.discharge, rng), "DATE").add("\n")
    b.add("Attending: ").add(f"{p.attending[0]} {p.attending[1]}", "PERSON").add(f", {cred}\n\n")

    # ---------- HPI ----------
    dx = rng.sample(DIAGNOSES, 2)
    key_fields += [["DIAGNOSIS", d.lower()] for d in dx]
    age_txt = str(p.age)
    b.add("HISTORY OF PRESENT ILLNESS:\n")
    b.add(f"{title} ").add(p.last, "PERSON").add(" is a ")
    b.add(age_txt, "AGE" if p.age > 89 else None)
    b.add(rng.choice(["-year-old ", " year old ", " y/o "]))
    b.add("man" if p.gender == "M" else "woman")
    b.add(f" with a history of {dx[0]} who presented on ")
    b.add(_fmt_date(p.admit, rng, with_year=False), "DATE")
    b.add(f" with symptoms consistent with {dx[1]}. ")
    b.add(rng.choice(["He" if p.gender == "M" else "She", "The patient"]))
    b.add(" was transferred from ")
    b.add(p.hospital, "HOSPITAL").add(" for further management. ")
    b.add("Primary care is with Dr. ").add(f"{p.pcp[0]} {p.pcp[1]}", "PERSON").add(".\n\n")

    # ---------- meds ----------
    b.add("MEDICATIONS ON DISCHARGE:\n")
    for med in rng.sample(MEDICATIONS, rng.randint(2, 4)):
        dose = rng.choice([5, 10, 20, 25, 40, 50, 81, 100, 500, 1000])
        unit = rng.choice(DOSE_UNITS)
        b.add(f"- {med} {dose} {unit} {rng.choice(['daily', 'twice daily', 'at bedtime', 'every 8 hours'])}\n")
        key_fields.append(["MEDICATION", med.lower()])
        key_fields.append(["DOSE", f"{med.lower()} {dose} {unit}"])
    b.add("\n")

    # ---------- labs ----------
    b.add("PERTINENT LABS:\n")
    for lab in rng.sample(LABS, 3):
        lo, hi, nd = LAB_RANGES[lab]
        val = round(rng.uniform(lo, hi), nd)
        val_s = f"{val:.{nd}f}" if nd else str(int(val))
        b.add(f"{lab} {val_s}")
        b.add(rng.choice([" on ", " drawn "]))
        b.add(_fmt_date(p.admit + timedelta(days=rng.randint(0, 2)), rng), "DATE").add(". ")
        key_fields.append(["LAB", f"{lab.lower()} {val_s}"])
    b.add("\n\n")

    # ---------- social / contact ----------
    b.add("SOCIAL HISTORY:\n")
    b.add("Lives in ").add(p.city, "LOCATION")
    b.add(f" with {rng.choice(['family', 'spouse', 'a roommate', 'no one'])}. ")
    b.add(f"Emergency contact is {p.contact_rel} ").add(f"{p.contact[0]} {p.contact[1]}", "PERSON")
    b.add(" at ").add(p.contact_phone, "PHONE").add(".\n\n")

    # ---------- plan / follow up ----------
    b.add("PLAN:\n")
    b.add(f"Continue current regimen for {dx[0]}. ")
    fu = p.discharge + timedelta(days=rng.randint(7, 21))
    b.add("Follow up with Dr. ").add(p.pcp[1], "PERSON").add(" on ").add(_fmt_date(fu, rng), "DATE")
    b.add(". Results portal: ").add(f"https://portal.{p.hospital.split()[0].lower().strip('.')}health.org/u/{p.mrn}", "URL").add("\n")
    if int(p.mrn) % 4 == 0:
        b.add("Portal source IP: ").add(f"192.0.2.{int(p.mrn) % 254 + 1}", "IP").add("\n")
    if rng.random() < 0.3:
        b.add(f"{title} ").add(p.last, "PERSON").add(" and ").add(p.contact[0], "PERSON")
        b.add(" verbalized understanding of the plan.\n")
    b.add("\nElectronically signed by: ").add(f"{p.attending[0]} {p.attending[1]}", "PERSON")
    b.add(f", {cred} on ").add(_fmt_date(p.discharge, rng), "DATE").add("\n")

    return {"id": doc_id, "patient_id": p.pid, "text": b.text, "spans": b.spans,
            "key_fields": key_fields}


def generate(out_dir: str | Path, n_patients: int = 500, seed: int = 7) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed + 1)
    pts = make_patients(n_patients, seed)
    import pandas as pd
    pd.DataFrame([p.to_row() for p in pts]).to_csv(out / "patients.csv", index=False)
    with open(out / "notes.jsonl", "w", encoding="utf-8") as f:
        for i, p in enumerate(pts):
            f.write(json.dumps(make_note(p, rng, f"doc{i:05d}")) + "\n")
    return {"patients": str(out / "patients.csv"), "notes": str(out / "notes.jsonl")}


def load_notes(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
