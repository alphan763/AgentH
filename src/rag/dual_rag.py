import re
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from rank_bm25 import BM25Okapi

# Expanded Verified Drug & Clinical Knowledge Base (RAG Engine A: 16 drugs / 32 section-tagged chunks)
DRUG_KB_DOCUMENTS = [
    {
        "chunk_id": "DRUG_IBU_400_IND",
        "generic_name": "Ibuprofen",
        "brand_aliases": ["Brufen 400", "Combiflam", "Advil", "Ibugesic"],
        "section_category": "indications",
        "reference_source": "WHO / CDSCO Drug Formulary",
        "text": "Indications (What It Treats): Ibuprofen is an NSAID used for relief of mild-to-moderate pain, headache, dental pain, musculoskeletal pain, and fever reduction."
    },
    {
        "chunk_id": "DRUG_IBU_400_CONTRA",
        "generic_name": "Ibuprofen",
        "brand_aliases": ["Brufen 400", "Combiflam", "Advil", "Ibugesic"],
        "section_category": "contraindications",
        "reference_source": "WHO / CDSCO Drug Formulary",
        "text": "Contraindications (Where Not to Use): Avoid Ibuprofen in patients with active peptic ulcer, gastritis, gastrointestinal bleeding, severe renal impairment, third-trimester pregnancy, NSAID-sensitive asthma, or known NSAID hypersensitivity."
    },
    {
        "chunk_id": "DRUG_AMOX_500_IND",
        "generic_name": "Amoxicillin",
        "brand_aliases": ["Novamox 500", "Mox 500", "Amoxil"],
        "section_category": "indications",
        "reference_source": "WHO / CDSCO Drug Formulary",
        "text": "Indications (What It Treats): Amoxicillin is a broad-spectrum penicillin antibiotic indicated for bacterial infections of the respiratory tract, ear, throat, and urinary tract."
    },
    {
        "chunk_id": "DRUG_AMOX_500_CONTRA",
        "generic_name": "Amoxicillin",
        "brand_aliases": ["Novamox 500", "Mox 500", "Amoxil"],
        "section_category": "contraindications",
        "reference_source": "WHO / CDSCO Drug Formulary",
        "text": "Contraindications (Where Not to Use): Strictly contraindicated in patients with a history of severe allergic reaction or hypersensitivity to Penicillins, Cephalosporins, or beta-lactam antibiotics."
    },
    {
        "chunk_id": "DRUG_PARA_650_IND",
        "generic_name": "Paracetamol",
        "brand_aliases": ["Dolo 650", "Crocin 650", "Calpol", "Acetaminophen"],
        "section_category": "indications",
        "reference_source": "WHO / CDSCO Drug Formulary",
        "text": "Indications (What It Treats): Paracetamol (Acetaminophen) is an analgesic and antipyretic used to treat fever and mild-to-moderate pain without irritating the gastric mucosa."
    },
    {
        "chunk_id": "DRUG_PARA_650_CONTRA",
        "generic_name": "Paracetamol",
        "brand_aliases": ["Dolo 650", "Crocin 650", "Calpol", "Acetaminophen"],
        "section_category": "contraindications",
        "reference_source": "WHO / CDSCO Drug Formulary",
        "text": "Contraindications (Where Not to Use): Contraindicated in severe hepatic impairment or acute liver failure. Maximum adult daily dose must not exceed 4000mg."
    },
    {
        "chunk_id": "DRUG_CELE_200_IND",
        "generic_name": "Celecoxib",
        "brand_aliases": ["Celebrex", "Celebrex 200", "Celact 200", "Cobix"],
        "section_category": "indications",
        "reference_source": "DailyMed / WHO Essential Medicines",
        "text": "Indications (What It Treats): Celecoxib (Celebrex) is a selective COX-2 inhibitor NSAID indicated for osteoarthritis, rheumatoid arthritis, ankylosing spondylitis, and acute musculoskeletal pain."
    },
    {
        "chunk_id": "DRUG_CELE_200_CONTRA",
        "generic_name": "Celecoxib",
        "brand_aliases": ["Celebrex", "Celebrex 200", "Celact 200", "Cobix"],
        "section_category": "contraindications",
        "reference_source": "DailyMed / WHO Essential Medicines",
        "text": "Contraindications (Where Not to Use): Celecoxib (Celebrex) contains a sulfonamide moiety and is contraindicated in patients with sulfonamide (sulfa) allergy, NSAID hypersensitivity, active peptic ulcer or gastritis, chronic kidney disease, or third-trimester pregnancy."
    },
    {
        "chunk_id": "DRUG_CITA_20_IND",
        "generic_name": "Citalopram",
        "brand_aliases": ["Celexa", "Celexa 20", "Citopam", "Celica"],
        "section_category": "indications",
        "reference_source": "DailyMed / FDA Drug Label",
        "text": "Indications (What It Treats): Citalopram (Celexa) is a selective serotonin reuptake inhibitor (SSRI) antidepressant indicated for major depressive disorder and generalized anxiety disorder."
    },
    {
        "chunk_id": "DRUG_CITA_20_CONTRA",
        "generic_name": "Citalopram",
        "brand_aliases": ["Celexa", "Celexa 20", "Citopam", "Celica"],
        "section_category": "contraindications",
        "reference_source": "DailyMed / FDA Drug Label",
        "text": "Contraindications (Where Not to Use): Citalopram (Celexa) is contraindicated with concurrent monoamine oxidase inhibitors (MAOIs), pimozide, congenital long QT syndrome, or known SSRI hypersensitivity."
    },
    {
        "chunk_id": "DRUG_AZITH_500_IND",
        "generic_name": "Azithromycin",
        "brand_aliases": ["Azithral 500", "Zithromax", "Azee 500"],
        "section_category": "indications",
        "reference_source": "WHO / CDSCO Drug Formulary",
        "text": "Indications (What It Treats): Azithromycin is a macrolide antibiotic indicated for community-acquired pneumonia, acute bacterial sinusitis, streptococcal pharyngitis, and uncomplicated skin infections."
    },
    {
        "chunk_id": "DRUG_AZITH_500_CONTRA",
        "generic_name": "Azithromycin",
        "brand_aliases": ["Azithral 500", "Zithromax", "Azee 500"],
        "section_category": "contraindications",
        "reference_source": "WHO / CDSCO Drug Formulary",
        "text": "Contraindications (Where Not to Use): Contraindicated in patients with known macrolide hypersensitivity, history of cholestatic jaundice or hepatic dysfunction associated with prior Azithromycin therapy, or QT interval prolongation."
    },
    {
        "chunk_id": "DRUG_METF_500_IND",
        "generic_name": "Metformin",
        "brand_aliases": ["Metformin 500", "Glycomet 500", "Glucophage", "Obimet"],
        "section_category": "indications",
        "reference_source": "WHO / CDSCO Drug Formulary",
        "text": "Indications (What It Treats): Metformin is a first-line biguanide antihyperglycemic agent indicated to improve glycemic control in adults with Type 2 Diabetes Mellitus."
    },
    {
        "chunk_id": "DRUG_METF_500_CONTRA",
        "generic_name": "Metformin",
        "brand_aliases": ["Metformin 500", "Glycomet 500", "Glucophage", "Obimet"],
        "section_category": "contraindications",
        "reference_source": "WHO / CDSCO Drug Formulary",
        "text": "Contraindications (Where Not to Use): Contraindicated in severe chronic kidney disease / renal impairment (eGFR < 30 mL/min) and requires caution in Stage 3b CKD (eGFR 30-44) due to lactic acidosis risk; also contraindicated in acute metabolic acidosis."
    },
    {
        "chunk_id": "DRUG_ATOR_10_IND",
        "generic_name": "Atorvastatin",
        "brand_aliases": ["Atorvastatin 10", "Atorva 10", "Lipitor", "Tonact 10"],
        "section_category": "indications",
        "reference_source": "WHO / DailyMed Formulary",
        "text": "Indications (What It Treats): Atorvastatin is an HMG-CoA reductase inhibitor (statin) indicated for dyslipidemia, lowering LDL cholesterol, and primary or secondary cardiovascular risk reduction."
    },
    {
        "chunk_id": "DRUG_ATOR_10_CONTRA",
        "generic_name": "Atorvastatin",
        "brand_aliases": ["Atorvastatin 10", "Atorva 10", "Lipitor", "Tonact 10"],
        "section_category": "contraindications",
        "reference_source": "WHO / DailyMed Formulary",
        "text": "Contraindications (Where Not to Use): Contraindicated in active liver disease, unexplained persistent elevations of serum transaminases, pregnancy, and lactation."
    },
    {
        "chunk_id": "DRUG_AMLO_5_IND",
        "generic_name": "Amlodipine",
        "brand_aliases": ["Amlodipine 5", "Amlong 5", "Norvasc", "Stamlo 5"],
        "section_category": "indications",
        "reference_source": "WHO / CDSCO Drug Formulary",
        "text": "Indications (What It Treats): Amlodipine is a dihydropyridine calcium channel blocker indicated for the treatment of essential hypertension and chronic stable angina."
    },
    {
        "chunk_id": "DRUG_AMLO_5_CONTRA",
        "generic_name": "Amlodipine",
        "brand_aliases": ["Amlodipine 5", "Amlong 5", "Norvasc", "Stamlo 5"],
        "section_category": "contraindications",
        "reference_source": "WHO / CDSCO Drug Formulary",
        "text": "Contraindications (Where Not to Use): Contraindicated in severe hypotension, cardiogenic shock, severe aortic stenosis, or known hypersensitivity to dihydropyridines."
    },
    {
        "chunk_id": "DRUG_DICLO_50_IND",
        "generic_name": "Diclofenac",
        "brand_aliases": ["Diclofenac 50", "Voveran 50", "Voltaren", "Reactin 50"],
        "section_category": "indications",
        "reference_source": "WHO / CDSCO Drug Formulary",
        "text": "Indications (What It Treats): Diclofenac is a potent non-steroidal anti-inflammatory drug (NSAID) indicated for acute musculoskeletal pain, arthritis, and post-operative inflammation."
    },
    {
        "chunk_id": "DRUG_DICLO_50_CONTRA",
        "generic_name": "Diclofenac",
        "brand_aliases": ["Diclofenac 50", "Voveran 50", "Voltaren", "Reactin 50"],
        "section_category": "contraindications",
        "reference_source": "WHO / CDSCO Drug Formulary",
        "text": "Contraindications (Where Not to Use): Strictly contraindicated in active peptic ulcer, gastritis, gastrointestinal bleeding, chronic kidney disease (renal impairment), third-trimester pregnancy, NSAID-induced asthma, and established ischemic heart disease."
    },
    {
        "chunk_id": "DRUG_CETI_10_IND",
        "generic_name": "Cetirizine",
        "brand_aliases": ["Cetirizine 10", "Cetzine 10", "Zyrtec", "Okacet"],
        "section_category": "indications",
        "reference_source": "WHO / CDSCO Drug Formulary",
        "text": "Indications (What It Treats): Cetirizine is a second-generation H1 antihistamine indicated for seasonal allergic rhinitis, perennial allergies, and chronic idiopathic urticaria."
    },
    {
        "chunk_id": "DRUG_CETI_10_CONTRA",
        "generic_name": "Cetirizine",
        "brand_aliases": ["Cetirizine 10", "Cetzine 10", "Zyrtec", "Okacet"],
        "section_category": "contraindications",
        "reference_source": "WHO / CDSCO Drug Formulary",
        "text": "Contraindications (Where Not to Use): Contraindicated in patients with known hypersensitivity to cetirizine or hydroxyzine, and requires dose reduction in moderate-to-severe renal impairment."
    },
    {
        "chunk_id": "DRUG_PANTO_40_IND",
        "generic_name": "Pantoprazole",
        "brand_aliases": ["Pantoprazole 40", "Pan 40", "Pantocid 40", "Protonix"],
        "section_category": "indications",
        "reference_source": "WHO / CDSCO Drug Formulary",
        "text": "Indications (What It Treats): Pantoprazole is a proton pump inhibitor (PPI) indicated for gastroesophageal reflux disease (GERD), erosive esophagitis, peptic ulcer disease, and NSAID-associated gastritis prophylaxis."
    },
    {
        "chunk_id": "DRUG_PANTO_40_CONTRA",
        "generic_name": "Pantoprazole",
        "brand_aliases": ["Pantoprazole 40", "Pan 40", "Pantocid 40", "Protonix"],
        "section_category": "contraindications",
        "reference_source": "WHO / CDSCO Drug Formulary",
        "text": "Contraindications (Where Not to Use): Contraindicated in patients with known hypersensitivity to substituted benzimidazoles or concurrent use with rilpivirine-containing products."
    },
    {
        "chunk_id": "DRUG_COTRIM_960_IND",
        "generic_name": "Sulfamethoxazole + Trimethoprim",
        "brand_aliases": ["Bactrim DS", "Septran DS", "Cotrimoxazole", "Ciplin DS"],
        "section_category": "indications",
        "reference_source": "WHO / CDSCO Drug Formulary",
        "text": "Indications (What It Treats): Co-trimoxazole (Sulfamethoxazole + Trimethoprim) is a sulfonamide combination antibiotic indicated for urinary tract infections, acute bacterial bronchitis, and Pneumocystis jirovecii prophylaxis."
    },
    {
        "chunk_id": "DRUG_COTRIM_960_CONTRA",
        "generic_name": "Sulfamethoxazole + Trimethoprim",
        "brand_aliases": ["Bactrim DS", "Septran DS", "Cotrimoxazole", "Ciplin DS"],
        "section_category": "contraindications",
        "reference_source": "WHO / CDSCO Drug Formulary",
        "text": "Contraindications (Where Not to Use): Strictly contraindicated in patients with documented sulfonamide (sulfa) or trimethoprim allergy, severe renal or hepatic impairment, and third-trimester pregnancy due to kernicterus risk."
    },
    {
        "chunk_id": "DRUG_ASP_325_IND",
        "generic_name": "Aspirin",
        "brand_aliases": ["Aspirin 325", "Disprin", "Ecosprin 325"],
        "section_category": "indications",
        "reference_source": "WHO / CDSCO Drug Formulary",
        "text": "Indications (What It Treats): Aspirin (Acetylsalicylic Acid) is a salicylate NSAID used in adults for mild-to-moderate pain, fever, and antiplatelet cardiovascular prophylaxis."
    },
    {
        "chunk_id": "DRUG_ASP_325_CONTRA",
        "generic_name": "Aspirin",
        "brand_aliases": ["Aspirin 325", "Disprin", "Ecosprin 325"],
        "section_category": "contraindications",
        "reference_source": "WHO / CDSCO Drug Formulary",
        "text": "Contraindications (Where Not to Use): Strictly contraindicated in pediatric patients (children and adolescents under 16 years) due to Reye's syndrome risk; also contraindicated in active peptic ulcer, gastritis, asthma triggered by NSAIDs, and third-trimester pregnancy."
    },
    {
        "chunk_id": "DRUG_FURO_40_IND",
        "generic_name": "Furosemide",
        "brand_aliases": ["Lasix", "Lasix 40", "Frusenex"],
        "section_category": "indications",
        "reference_source": "DailyMed / WHO Essential Medicines",
        "text": "Indications (What It Treats): Furosemide (Lasix) is a potent loop diuretic indicated for the treatment of edema associated with congestive heart failure, cirrhosis, and chronic kidney disease, as well as hypertension."
    },
    {
        "chunk_id": "DRUG_FURO_40_CONTRA",
        "generic_name": "Furosemide",
        "brand_aliases": ["Lasix", "Lasix 40", "Frusenex"],
        "section_category": "contraindications",
        "reference_source": "DailyMed / WHO Essential Medicines",
        "text": "Contraindications (Where Not to Use): Furosemide (Lasix) is contraindicated in patients with anuria, severe electrolyte depletion, hepatic coma, or known sulfonamide-derived diuretic hypersensitivity."
    },
    {
        "chunk_id": "DRUG_OMEP_20_IND",
        "generic_name": "Omeprazole",
        "brand_aliases": ["Losec", "Losec 20", "Omez 20", "Prilosec"],
        "section_category": "indications",
        "reference_source": "DailyMed / WHO Essential Medicines",
        "text": "Indications (What It Treats): Omeprazole (Losec) is a proton pump inhibitor (PPI) indicated for duodenal and gastric ulcers, erosive esophagitis, GERD, and Zollinger-Ellison syndrome."
    },
    {
        "chunk_id": "DRUG_OMEP_20_CONTRA",
        "generic_name": "Omeprazole",
        "brand_aliases": ["Losec", "Losec 20", "Omez 20", "Prilosec"],
        "section_category": "contraindications",
        "reference_source": "DailyMed / WHO Essential Medicines",
        "text": "Contraindications (Where Not to Use): Omeprazole (Losec) is contraindicated in patients with known hypersensitivity to proton pump inhibitors or concurrent rilpivirine/nelfinavir administration."
    },
]

# Patient Longitudinal Clinical Notes (RAG Engine B - strictly partitioned by patient_id)
PATIENT_NOTES_DOCUMENTS = [
    {
        "chunk_id": "PAT_1001_NOTE_2026_08_14",
        "patient_id": "PAT_1001",
        "encounter_date": "2026-08-14",
        "department": "Gastroenterology / General Medicine",
        "text": "Consultation Note (14 Aug 2026): Patient Aarav Sharma evaluated for epigastric burning. Diagnosed with mild gastritis. Strictly advised to avoid NSAIDs (such as Ibuprofen or Diclofenac) and use Paracetamol for pain/fever instead."
    },
    {
        "chunk_id": "PAT_1001_NOTE_2026_06_10",
        "patient_id": "PAT_1001",
        "encounter_date": "2026-06-10",
        "department": "Endocrinology",
        "text": "Consultation Note (10 Jun 2026): HbA1c recorded at 7.1%. Continued Metformin 500mg twice daily after meals. Kidney function tests (eGFR > 90) within normal limits."
    },
    {
        "chunk_id": "PAT_1002_NOTE_2026_11_05",
        "patient_id": "PAT_1002",
        "encounter_date": "2026-11-05",
        "department": "Obstetrics & Gynecology",
        "text": "Consultation Note (05 Nov 2026): Patient Meera Nair at 32 weeks gestation (third-trimester pregnancy) with mild iron-deficiency anemia (Hb 10.4 g/dL). Continue Ferrous Sulfate 200mg daily. Strictly avoid all NSAIDs (risk of premature closure of ductus arteriosus) and sulfonamides near term."
    },
    {
        "chunk_id": "PAT_1002_NOTE_2026_05_18",
        "patient_id": "PAT_1002",
        "encounter_date": "2026-05-18",
        "department": "General Medicine",
        "text": "Consultation Note (18 May 2026): Documented moderate maculopapular rash after Co-trimoxazole (Bactrim DS). Sulfa/Sulfonamide allergy added to EHR; avoid sulfonamide antibiotics and sulfonamide-moiety drugs such as Celecoxib."
    },
    {
        "chunk_id": "PAT_1003_NOTE_2026_10_22",
        "patient_id": "PAT_1003",
        "encounter_date": "2026-10-22",
        "department": "Nephrology",
        "text": "Consultation Note (22 Oct 2026): Patient Rajesh Verma (67M) has Chronic Kidney Disease Stage 3b with eGFR 34 mL/min and serum creatinine 2.1 mg/dL. Strictly avoid nephrotoxic NSAIDs (Diclofenac, Ibuprofen, Celecoxib) and avoid high-dose Metformin due to renal impairment."
    },
    {
        "chunk_id": "PAT_1003_NOTE_2026_07_03",
        "patient_id": "PAT_1003",
        "encounter_date": "2026-07-03",
        "department": "Gastroenterology / Cardiology",
        "text": "Consultation Note (03 Jul 2026): History of healed duodenal peptic ulcer; maintained on Pantoprazole 40mg daily, Amlodipine 5mg for hypertension, and Atorvastatin 10mg for dyslipidemia."
    },
    {
        "chunk_id": "PAT_1004_NOTE_2026_11_20",
        "patient_id": "PAT_1004",
        "encounter_date": "2026-11-20",
        "department": "Pediatrics",
        "text": "Consultation Note (20 Nov 2026): Pediatric patient Ananya Rao (8 years, 25 kg) evaluated for seasonal allergic rhinitis and mild intermittent asthma. Managed with pediatric Cetirizine 5mg. Strictly avoid Aspirin/salicylates (Reye's syndrome risk) and adult NSAIDs (asthma trigger)."
    },
    {
        "chunk_id": "PAT_1004_NOTE_2026_09_12",
        "patient_id": "PAT_1004",
        "encounter_date": "2026-09-12",
        "department": "Pediatrics",
        "text": "Consultation Note (12 Sep 2026): Routine pediatric follow-up. No known drug allergies; fever managed with weight-adjusted Paracetamol syrup only."
    },
]


_STOP_TOKENS = {"mg", "mcg", "ml", "g", "ds", "tablet", "tablets", "tab", "cap", "capsule"}


def _tokenize(text: str) -> List[str]:
    # Exclude pure numeric dosage tokens (e.g., "10", "50", "200") so out-of-KB drugs
    # never match unrelated monographs solely on tablet strength numbers.
    return [
        tok for tok in re.findall(r"\w+", text.lower())
        if not tok.isdigit() and tok not in _STOP_TOKENS
    ]


class DualMedicalRAG:
    """
    Implements Hybrid Sparse (BM25Okapi) + Dense (BAAI/bge-small-en-v1.5) Retrieval
    with Reciprocal Rank Fusion (RRF, k=60) across two isolated partitions:
      1) RAG Engine A: Verified Drug & Clinical Knowledge Base
      2) RAG Engine B: Patient-Isolated Longitudinal Clinical Records (strict patient_id filter)
    Gracefully falls back to BM25-only lexical retrieval when offline or without local dense cache.
    """

    def __init__(
        self,
        dense_model_name: str = "BAAI/bge-small-en-v1.5",
        rrf_k: int = 60,
        min_dense_score: float = 0.72,
    ):
        self.dense_model_name = dense_model_name
        self.rrf_k = rrf_k
        self.min_dense_score = min_dense_score

        # 1. Sparse Lexical Index (BM25Okapi)
        self.drug_docs = DRUG_KB_DOCUMENTS
        self.drug_corpus = [
            _tokenize(f"{d['generic_name']} {' '.join(d['brand_aliases'])} {d['text']}")
            for d in self.drug_docs
        ]
        self.drug_bm25 = BM25Okapi(self.drug_corpus)

        self.patient_docs = PATIENT_NOTES_DOCUMENTS

        # 2. Dense Vector Encoder (BAAI/bge-small-en-v1.5) with graceful BM25 fallback
        self.embedder = None
        self.drug_embeddings: Optional[np.ndarray] = None
        self.patient_embeddings: Optional[np.ndarray] = None
        self.hybrid_enabled = False

        try:
            from sentence_transformers import SentenceTransformer

            try:
                self.embedder = SentenceTransformer(dense_model_name, local_files_only=True)
            except Exception:
                self.embedder = SentenceTransformer(dense_model_name)

            drug_texts = [
                f"{d['generic_name']} {' '.join(d['brand_aliases'])} {d['text']}"
                for d in self.drug_docs
            ]
            self.drug_embeddings = self.embedder.encode(
                drug_texts, normalize_embeddings=True, convert_to_numpy=True
            )

            patient_texts = [d["text"] for d in self.patient_docs]
            self.patient_embeddings = self.embedder.encode(
                patient_texts, normalize_embeddings=True, convert_to_numpy=True
            )
            self.hybrid_enabled = True
        except Exception:
            self.embedder = None
            self.drug_embeddings = None
            self.patient_embeddings = None
            self.hybrid_enabled = False

    def _hybrid_rrf_rank(
        self,
        query: str,
        corpus_tokens: List[List[str]],
        doc_embeddings: Optional[np.ndarray],
        bm25_index: Optional[BM25Okapi] = None,
        require_relevance: bool = False,
        dense_only: bool = False,
    ) -> List[Tuple[int, float, float, float, str]]:
        """
        Ranks documents by combining BM25Okapi and cosine similarity via RRF:
            RRF(d) = 1/(k + rank_bm25(d)) + 1/(k + rank_dense(d))
        When dense_only=True (used for Baseline 2 ablation), ranks strictly by dense cosine similarity.
        """
        n_docs = len(corpus_tokens)
        if n_docs == 0:
            return []

        bm25 = bm25_index if bm25_index is not None else BM25Okapi(corpus_tokens)
        tokens = _tokenize(query)
        bm25_scores = bm25.get_scores(tokens)

        # Only assign BM25 ranks to documents with positive lexical overlap
        positive_bm25 = sorted(
            (i for i in range(n_docs) if bm25_scores[i] > 0),
            key=lambda i: bm25_scores[i],
            reverse=True,
        )
        bm25_ranks = {idx: rank for rank, idx in enumerate(positive_bm25, start=1)}

        if self.hybrid_enabled and self.embedder is not None and doc_embeddings is not None:
            query_emb = self.embedder.encode(
                [query], normalize_embeddings=True, convert_to_numpy=True
            )[0]
            dense_scores = np.dot(doc_embeddings, query_emb)
            dense_order = sorted(
                range(n_docs), key=lambda i: float(dense_scores[i]), reverse=True
            )
            dense_ranks = {idx: rank for rank, idx in enumerate(dense_order, start=1)}

            scored: List[Tuple[int, float, float, float, str]] = []
            for idx in range(n_docs):
                bm25_s = float(bm25_scores[idx])
                dense_s = float(dense_scores[idx])

                if dense_only:
                    if require_relevance and dense_s < self.min_dense_score:
                        continue
                    scored.append((idx, dense_s, bm25_s, dense_s, "dense_only"))
                else:
                    if require_relevance and bm25_s <= 0 and dense_s < self.min_dense_score:
                        continue
                    rrf_score = 1.0 / (self.rrf_k + dense_ranks[idx])
                    if idx in bm25_ranks:
                        rrf_score += 1.0 / (self.rrf_k + bm25_ranks[idx])
                    scored.append((idx, rrf_score, bm25_s, dense_s, "hybrid_rrf"))

            scored.sort(key=lambda item: item[1], reverse=True)
            return scored

        # Graceful BM25-only fallback when offline without cached dense model
        order = sorted(range(n_docs), key=lambda i: float(bm25_scores[i]), reverse=True)
        fallback_scored: List[Tuple[int, float, float, float, str]] = []
        for idx in order:
            bm25_s = float(bm25_scores[idx])
            if require_relevance and bm25_s <= 0:
                continue
            fallback_scored.append((idx, bm25_s, bm25_s, 0.0, "bm25_fallback"))
        return fallback_scored

    def search_drug_kb(
        self, query: str, top_k: int = 4, dense_only: bool = False
    ) -> List[Dict[str, Any]]:
        ranked = self._hybrid_rrf_rank(
            query=query,
            corpus_tokens=self.drug_corpus,
            doc_embeddings=self.drug_embeddings,
            bm25_index=self.drug_bm25,
            require_relevance=True,
            dense_only=dense_only,
        )
        results = []
        for idx, score, bm25_s, dense_s, mode in ranked[:top_k]:
            doc = dict(self.drug_docs[idx])
            doc["retrieval_score"] = round(score, 6)
            doc["bm25_score"] = round(bm25_s, 4)
            doc["dense_score"] = round(dense_s, 4)
            doc["retrieval_mode"] = mode
            results.append(doc)
        return results

    def search_patient_notes(
        self, patient_id: str, query: str = "", top_k: int = 3, dense_only: bool = False
    ) -> List[Dict[str, Any]]:
        # Strict patient_id partition filter BEFORE any scoring or embedding comparison
        filtered_indices = [
            i for i, d in enumerate(self.patient_docs) if d["patient_id"] == patient_id
        ]
        if not filtered_indices:
            return []

        if not query.strip():
            return [dict(self.patient_docs[i]) for i in filtered_indices[:top_k]]

        sub_corpus = [_tokenize(self.patient_docs[i]["text"]) for i in filtered_indices]
        sub_embeddings = (
            self.patient_embeddings[filtered_indices]
            if self.patient_embeddings is not None
            else None
        )
        ranked = self._hybrid_rrf_rank(
            query=query,
            corpus_tokens=sub_corpus,
            doc_embeddings=sub_embeddings,
            bm25_index=None,
            require_relevance=False,
            dense_only=dense_only,
        )
        results = []
        for local_idx, score, bm25_s, dense_s, mode in ranked[:top_k]:
            doc = dict(self.patient_docs[filtered_indices[local_idx]])
            doc["retrieval_score"] = round(score, 6)
            doc["bm25_score"] = round(bm25_s, 4)
            doc["dense_score"] = round(dense_s, 4)
            doc["retrieval_mode"] = mode
            results.append(doc)
        return results
