export type Organ = "LUAD" | "CRC" | "PDAC" | "BRCA" | "PRAD" | "STAD" | "UCEC";
export type Assay = "NGS_DNA" | "NGS_RNA" | "PCR" | "FISH" | "IHC" | "MSI_PCR" | "GERMLINE" | "PSMA_PET" | "MODEL" | "UNKNOWN";

export interface FindingIn { gene: string; alteration: string; assay: Assay; source: "reported" | "model" }

export interface TherapyOption {
  approval_id: string; brand: string; drug: string; approval_type: "regular" | "accelerated" | "see_label";
  matched_on: string[]; indication_excerpt: string; label_date: string; label_url: string;
  boxed_warning: string | null; contraindications: string | null; organ_scope: string; caveats: string[];
}
export interface Evidence {
  evidence_id: string; profile: string; therapies: string; direction: string; level: string; significance: string;
  citation: string; citation_id: string; source_type: string; url: string; disease: string;
}
export interface TherapyReport {
  organ: Organ; options: TherapyOption[];
  not_indicated: { approval_id: string; drug: string; reason: string; label_url?: string }[];
  reflex_plan: { gene: string; recommended_assay: string; reason: string; note: string | null }[];
  supporting_evidence: Evidence[]; unmapped_findings: string[];
  tier_b_findings: { gene: string; alteration: string; assay: string; source: string; status: string }[];
  kb_version: Record<string, string | null>; disclaimer: string;
  audit: { input_sha256: string; kb_built_at: string | null; engine: string };
}
export interface KbInfo {
  meta: Record<string, string>;
  approvals: { id: string; brand: string; drug: string; organ: string; approval_type: string; label_date: string; alterations?: string[]; requires?: string[] }[];
  disclaimer: string;
}

export interface BiomarkerResult {
  label: string; probability: number; decision: "likely_positive" | "likely_negative" | "abstain"; conformal_q: number;
  inferred_finding?: { gene: string; alteration: string };
  validation?: { auroc: number; auroc_ci95: [number, number]; n: number; positives: number; no_signal?: boolean };
}
export interface DiagnosisTask {
  classes: string[]; probs: number[]; top: string; set: string[]; selected_organ?: string; agrees?: boolean;
  validation: { n?: number; accuracy?: number; accuracy_ci95?: [number, number]; macro_auroc?: number; macro_auroc_ci95?: [number, number];
    external?: { n: number; accuracy: number; accuracy_ci95: [number, number]; macro_auroc: number } | null; serving?: { accuracy: number; macro_auroc: number } | null };
}
export interface SlideResult {
  organ: Organ; results: BiomarkerResult[]; seconds: number; diagnosis?: Record<string, DiagnosisTask>;
  slide: { width: number; height: number; mpp: number; tissue_tiles: number; tiles_analysed: number; thumbnail_b64: string; heat: { x: number; y: number; w: number; size: number }[] };
  top_tiles: { attention: number; image_b64: string; x: number; y: number }[];
  model: { encoder: string; heads: string; ensemble: number; alpha: number; note: string };
}
export interface JobStatus { status: "queued" | "running" | "done" | "error"; stage: string; progress: number; error?: string | null; result?: SlideResult }
export interface ModelsInfo { diagnosis?: Record<string, unknown>; serving_encoder?: "hb" | "h0"; extras?: Record<string, unknown>; ready: boolean; state: "loading" | "ready" | "unavailable"; error: string | null; organs: Organ[]; tile_budget: number; max_upload_mb: number; formats: string[]; metrics: Record<string, unknown> }

export interface OmicsResult {
  organ: Organ; genes_used: number; gene_coverage: number;
  results: (BiomarkerResult & { fused?: { probability: number; decision: BiomarkerResult["decision"]; conformal_q: number; uses_slide: boolean; auroc_complete_case?: number | null } })[];
  model: { heads: string; ensemble: number; alpha: number; note: string };
  origin?: { classes: string[]; probs: number[]; top: string; set: string[]; selected_organ: string; agrees: boolean; validation?: { accuracy?: number } } | null;
}
