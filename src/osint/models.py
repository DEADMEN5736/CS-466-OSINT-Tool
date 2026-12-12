"""Pydantic models: the structured-output contract between the LLM and the rest of the app."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator

EMAIL_RE = re.compile(r"^[\w.+-]+@[\w-]+(\.[\w-]+)+$")


# ---------- Target resolution ----------

class TargetCompany(BaseModel):
    """The organization the LLM decided is the target, plus its official website."""

    name: str = Field(description="Official organization name")
    website: str | None = Field(None, description="Official website root URL, e.g. https://www.example.com")
    confidence: Literal["high", "medium", "low"] = "medium"
    reasoning: str = Field("", description="One or two sentences explaining the choice")

    @field_validator("website")
    @classmethod
    def normalize_website(cls, v: str | None) -> str | None:
        if not v:
            return None
        v = v.strip()
        if not v.startswith(("http://", "https://")):
            v = "https://" + v
        return v


class OrgCandidate(BaseModel):
    """An organization found at (or near) the geocoded address."""

    name: str
    category: str = ""
    website: str | None = None
    distance_m: float | None = None
    source: str = "OpenStreetMap"


# ---------- Extraction ----------

class Employee(BaseModel):
    """A named individual found on the target's website."""

    name: str = Field(description="Full personal name of a real individual. Never a job title or department.")
    title: str | None = Field(None, description="Job title / position")
    department: str | None = Field(None, description="Department, office or team")
    email: str | None = None
    phone: str | None = None
    location: str | None = Field(None, description="Office / building / room if listed")
    affiliation: Literal["employee", "affiliate", "external", "student"] = Field(
        "employee",
        description=("employee = works for the organization (staff, faculty, executives); "
                     "affiliate = board member, trustee, advisory council, emeritus, adjunct; "
                     "external = works for a different organization (e.g. advisor employed elsewhere); "
                     "student = student, student worker, graduate assistant or alumnus (out of scope)"),
    )

    @field_validator("email")
    @classmethod
    def valid_email(cls, v: str | None) -> str | None:
        if v is None:
            return None
        from .analysis import deobfuscate

        v = deobfuscate(v.strip().removeprefix("mailto:")).lower()  # 'jdoe [at] x.edu' as written on the page
        return v if EMAIL_RE.match(v) else None

    @field_validator("phone")
    @classmethod
    def clean_phone(cls, v: str | None) -> str | None:
        from .analysis import normalize_phone

        return normalize_phone(v)

    @field_validator("name")
    @classmethod
    def clean_name(cls, v: str) -> str:
        v = re.sub(r"\s+['’‘`]\d{2}\b", "", v)  # alumni class years: "Jane Doe ’18"
        return re.sub(r"\s+", " ", v).strip(" ,")


class RoleContact(BaseModel):
    """A shared / role-based mailbox or phone line (helpdesk@, hr@, dean's office)."""

    label: str = Field(description="What the contact is for, e.g. 'IT Help Desk', 'HR'")
    email: str | None = None
    phone: str | None = None

    @field_validator("phone")
    @classmethod
    def clean_phone(cls, v: str | None) -> str | None:
        from .analysis import normalize_phone

        return normalize_phone(v)

    @field_validator("email")
    @classmethod
    def valid_email(cls, v: str | None) -> str | None:
        if v is None:
            return None
        from .analysis import deobfuscate

        v = deobfuscate(v.strip().removeprefix("mailto:")).lower()  # 'jdoe [at] x.edu' as written on the page
        return v if EMAIL_RE.match(v) else None


class PageExtraction(BaseModel):
    """Structured output of the people-extraction LLM call for one page."""

    employees: list[Employee] = Field(default_factory=list)
    role_contacts: list[RoleContact] = Field(default_factory=list)


class DocumentAnalysis(BaseModel):
    """Structured output of the document-analysis LLM call (handbooks, policies)."""

    title: str = Field(description="Document title")
    doc_type: Literal["employee handbook", "student handbook", "faculty handbook", "policy",
                      "IT/security policy", "org chart", "other"] = "other"
    summary: str = Field(description="2-4 sentence neutral summary")
    security_relevant_items: list[str] = Field(
        default_factory=list,
        description=("Facts an authorized penetration tester would note: IT/help-desk processes, "
                     "password or MFA rules, badge/physical access, remote access/VPN, software in use, "
                     "reporting chains, vendor names, social-engineering pretext material."),
    )
    sensitivity: Literal["low", "medium", "high"] = "low"


Severity = Literal["critical", "high", "medium", "low", "info"]
SEVERITY_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}


class Finding(BaseModel):
    """One pentest-report finding: what was found, how bad it is, the evidence and the fix."""

    title: str = Field(description="Short finding title, e.g. 'Faculty handbook exposes help-desk reset process'")
    severity: Severity = Field(description="critical/high/medium/low/info for an external social-engineering attacker")
    category: Literal["people exposure", "email security", "document exposure", "social engineering",
                      "infrastructure", "other"] = "other"
    evidence: str = Field(description="Concrete evidence: counts, quotes, or URLs from the data provided")
    recommendation: str = Field(description="Specific defensive action")
    source: Literal["automated check", "LLM analysis"] = "LLM analysis"


class ReconSummary(BaseModel):
    """Final executive summary produced by the LLM over all findings."""

    executive_summary: str
    email_format: str | None = Field(None, description="Inferred email address pattern, e.g. first initial + last name")
    findings: list[Finding] = Field(default_factory=list,
                                    description="Additional findings NOT already covered by the automated checks")
    suggested_questions: list[str] = Field(
        default_factory=list,
        description="4-6 short questions an assessor could ask a Q&A assistant over these documents and people; "
                    "each must be answerable from the data above")


# ---------- Internal records (not LLM output) ----------

class EmployeeRecord(Employee):
    source_url: str
    photo_url: str | None = None
    photo_source: str | None = None  # None = the client's own site; "gravatar" = the person's Gravatar
    photo_file: str | None = None  # local copy (osint/photos.py), shown instead of loading photo_url
    social_links: list[str] = Field(default_factory=list)
    profile_url: str | None = None
    enriched_from: str | None = None
    email_inferred: str | None = None  # pattern-based guess; never mixed into `email`
    manager: str | None = None  # inferred from titles (osint/orgchart.py), a hypothesis
    direct_reports: list[str] = Field(default_factory=list)


class RoleContactRecord(RoleContact):
    source_url: str


class DocumentRecord(DocumentAnalysis):
    url: str
    file_type: str = "html"
    pages_read: int | None = None
    metadata: dict = Field(default_factory=dict)  # PDF author / creator software / dates
