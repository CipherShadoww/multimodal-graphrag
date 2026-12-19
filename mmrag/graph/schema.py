"""Fixed KG schema. Constraining extraction to these types keeps the graph consistent
(no WORKS_FOR vs EMPLOYED_BY vs WORKS_AT drift), which is what makes text-to-Cypher work."""

ALLOWED_NODES = [
    "Person", "Organization", "Vendor", "Team", "System", "Product", "Meeting",
    "Project", "Vulnerability", "Incident", "Ticket", "Policy", "Location",
]

ALLOWED_RELATIONSHIPS = [
    "WORKS_AT",          # Person -> Organization
    "MEMBER_OF",         # Person -> Team
    "HAS_ROLE",          # (not used as edge: roles go on Person.role) kept for LLM clarity
    "LEADS",             # Person -> Team/Project
    "REPORTS_TO",        # Person -> Person
    "PRESENTED",         # Person -> Meeting
    "FLAGGED",           # Person/Meeting -> Vendor/Vulnerability/Incident
    "SUPPLIES",          # Vendor -> System/Product/Organization
    "USES",              # Organization/Team -> System/Product/Vendor
    "AFFECTS",           # Vulnerability/Incident -> System/Team
    "HAS_VULNERABILITY", # System/Product -> Vulnerability
    "RESPONSIBLE_FOR",   # Person/Team -> Project/System/Vulnerability
    "APPROVED",          # Person -> Project/Policy
    "PART_OF",           # Team/System -> Organization/System
    "LOCATED_IN",        # Organization/Team -> Location
    "DISCUSSED",         # Meeting -> anything
    "TRACKED_IN",        # Vulnerability/Incident -> Ticket
    "RELATED_TO",        # fallback
]
ALLOWED_RELATIONSHIPS.remove("HAS_ROLE")

# Internal (never produced by the LLM extractor)
PROVENANCE_REL = "MENTIONED_IN"   # (:Entity)-[:MENTIONED_IN]->(:Chunk)
