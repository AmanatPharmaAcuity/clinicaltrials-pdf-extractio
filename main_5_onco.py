"""
Clinical Trial Data Extractor - TWO-PASS EXTRACTION (ENHANCED FOR ONCOLOGY)
Pass 1: Detailed outcome measures with subgroups
Pass 2: Study metadata + treatment arm summaries
ADDED: Comprehensive oncology-specific fields
"""

import os
from typing import List, Literal, Optional, Dict, Any
import base64
import json

from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
import instructor
import google.generativeai as genai
from pydantic import BaseModel, Field
import fitz
from dotenv import load_dotenv

load_dotenv()

# ============================================================================
# PASS 1 SCHEMA: DETAILED OUTCOME MEASURES
# ============================================================================

class StatisticalAnalysis(BaseModel):
    comparisonGroups: List[str]
    testType: Optional[Literal["Superiority", "NonInferiority", "Equivalence", "Other"]] = None
    method: Optional[str] = None
    pValue: Optional[float] = None
    hazardRatio: Optional[float] = None
    hazardRatio_CI: Optional[str] = None
    estimationParameter: Optional[str] = None
    estimatedValue: Optional[float] = None
    confidenceInterval: Optional[float] = None
    comments: Optional[str] = None
    source: Optional[str] = Field(None, description="PDF location reference (e.g., 'Page 5, Table 2' or 'Page 12, Results section, Figure 3')")


class OutcomeMeasureData(BaseModel):
    measureType: Literal["Count", "Mean", "Median", "LeastSquaresMean", "GeometricMean", "GeometricLeastSquaresMean", "Number"] = "Median"
    dispersionType: Literal["NotApplicable", "StandardDeviation", "StandardError", "InterQuartileRange", "FullRange", "80ConfidenceInterval", "90ConfidenceInterval", "95ConfidenceInterval", "97.5ConfidenceInterval", "99ConfidenceInterval", "OtherConfidenceInterval", "GeometricCoefficientOfVariation"] = "95ConfidenceInterval"
    value: str
    dispersionValue: Optional[str] = None
    unitOfMeasure: str = "months"
    naExplanation: Optional[str] = None
    source: Optional[str] = Field(None, description="PDF location reference for this value (e.g., 'Page 5, Table 2' or 'Page 12, Results section, Figure 3')")


class OutcomeGroup(BaseModel):
    title: str = Field(description="Group name")
    description: str = Field(description="Group description")
    participantsAnalyzed: int = Field(description="Number analyzed")
    unitsAnalyzed: Optional[int] = None
    data: OutcomeMeasureData


class OutcomeMeasure(BaseModel):
    title: str
    type: Literal["Primary", "Secondary", "OtherPreSpecified", "PostHoc"]
    description: Optional[str] = None
    timeFrame: str
    anticipatedReportingDate: Optional[str] = None
    populationDescription: Optional[str] = None
    typeOfUnits: Optional[str] = None
    groups: List[OutcomeGroup]
    statisticalAnalyses: Optional[List[StatisticalAnalysis]] = None
    source: Optional[str] = Field(None, description="PDF location reference for this outcome measure (e.g., 'Page 8-10, Results section' or 'Table 3, page 12')")


class OutcomeMeasuresNodeProperties(BaseModel):
    measures: List[OutcomeMeasure]


class OutcomeMeasuresNode(BaseModel):
    id: str
    type: Literal["OutcomeMeasures"]
    properties: OutcomeMeasuresNodeProperties


class DetailedOutcomesResponse(BaseModel):
    nodes: List[OutcomeMeasuresNode]


# ============================================================================
# PASS 2 SCHEMA: STUDY METADATA + TREATMENT ARM SUMMARIES (ENHANCED)
# ============================================================================

class StudyMetadata(BaseModel):
    # Core study information
    nctNumber: Optional[str] = None
    studyName: Optional[str] = None
    sponsor: Optional[str] = None
    clinicalTrialPhase: Optional[str] = None
    studyDesign: Optional[str] = None
    indication: Optional[str] = None
    patientPopulation: Optional[str] = None
    studyDuration: Optional[str] = None
    primaryEndpointTimepoint: Optional[str] = None
    backgroundTherapy: Optional[str] = None
    studyCompletionDate: Optional[str] = None
    
    # RA/autoimmune specific (keep for backward compatibility)
    concomitantMethotrexateUsePercent: Optional[float] = Field(None, description="RA trials only: Percentage using methotrexate")
    priorBiologicDMARDUsePercent: Optional[float] = Field(None, description="RA trials only: Prior biologic DMARD use")
    
    # ONCOLOGY: Study dates and enrollment (NEW)
    actualEnrollmentStart: Optional[str] = Field(None, description="ONCOLOGY: Actual study start date")
    actualEnrollmentEnd: Optional[str] = Field(None, description="ONCOLOGY: Actual enrollment completion date")
    primaryCompletionDate: Optional[str] = Field(None, description="ONCOLOGY: Primary endpoint data collection completion")
    studyFirstPosted: Optional[str] = Field(None, description="ONCOLOGY: Date first posted on ClinicalTrials.gov")
    lastUpdatePosted: Optional[str] = Field(None, description="ONCOLOGY: Last update posted date")
    
    # ONCOLOGY: Study design details (NEW)
    numberOfArms: Optional[int] = Field(None, description="ONCOLOGY: Total number of treatment arms")
    randomizationStatus: Optional[str] = Field(None, description="ONCOLOGY: Randomized or non-randomized")
    allocationRatio: Optional[str] = Field(None, description="ONCOLOGY: e.g., '1:1', '2:1'")
    studyLocations: Optional[List[str]] = Field(None, description="ONCOLOGY: List of study sites/countries")
    multiCenter: Optional[bool] = Field(None, description="ONCOLOGY: Whether multicenter study")
    
    # ONCOLOGY: Endpoints (NEW)
    primaryEndpoint: Optional[str] = Field(None, description="ONCOLOGY: Primary endpoint description")
    secondaryEndpoints: Optional[List[str]] = Field(None, description="ONCOLOGY: List of secondary endpoints")
    assessmentSchedule: Optional[str] = Field(None, description="ONCOLOGY: e.g., 'Every 6 weeks', 'Every 42 days'")
    
    # ONCOLOGY: Follow-up (NEW)
    medianFollowUpMonths: Optional[float] = Field(None, description="ONCOLOGY: Median follow-up duration for survival")
    survivalFollowUpOngoing: Optional[bool] = Field(None, description="ONCOLOGY: Whether survival follow-up continues")
    
    # ONCOLOGY: Statistical design (NEW)
    sampleSizeJustification: Optional[str] = Field(None, description="ONCOLOGY: Sample size calculation rationale")
    expectedEventsForAnalysis: Optional[int] = Field(None, description="ONCOLOGY: Target number of events (e.g., PFS events)")
    statisticalPower: Optional[float] = Field(None, description="ONCOLOGY: Statistical power (e.g., 0.80 for 80%)")
    alphaLevel: Optional[float] = Field(None, description="ONCOLOGY: Significance level (e.g., 0.025 for one-sided)")
    interimAnalysisPlanned: Optional[bool] = Field(None, description="ONCOLOGY: Whether interim analysis conducted")
    
    # ONCOLOGY: Regulatory and ethics (NEW)
    irbApproval: Optional[bool] = Field(None, description="ONCOLOGY: IRB/Ethics committee approval obtained")
    informedConsentObtained: Optional[bool] = Field(None, description="ONCOLOGY: Written informed consent required")
    dataMonitoringCommittee: Optional[bool] = Field(None, description="ONCOLOGY: Whether DMC/DSMB involved")
    
    # SOURCE REFERENCES: Map of field names to PDF locations
    sourceReferences: Optional[Dict[str, str]] = Field(None, description="PDF location references for fields (e.g., {'nctNumber': 'Page 1, Title', 'studyDesign': 'Page 2, Methods section'})")


class BaselineDemographics(BaseModel):
    # Age
    ageMeanYears: Optional[float] = None
    ageMedianYears: Optional[float] = None
    ageRange: Optional[str] = None
    
    # Gender
    genderFemalePercent: Optional[float] = None
    genderMalePercent: Optional[float] = None
    
    # RA/autoimmune specific (keep for backward compatibility)
    diseaseDurationYears: Optional[float] = Field(None, description="RA trials only: Disease duration")
    baselineDAS28CRP: Optional[float] = Field(None, description="RA trials only: DAS28-CRP score")
    baselineHAQDI: Optional[float] = Field(None, description="RA trials only: HAQ-DI score")
    rfPositivePercent: Optional[float] = Field(None, description="RA trials only: Rheumatoid factor positive")
    antiCCPPositivePercent: Optional[float] = Field(None, description="RA trials only: Anti-CCP positive")
    
    # General demographics
    race: Optional[Dict[str, float]] = Field(None, description="Race distribution (e.g., {'White': 80.0, 'Asian': 15.0})")
    ethnicity: Optional[Dict[str, float]] = Field(None, description="ONCOLOGY: Ethnicity distribution")
    region: Optional[Dict[str, float]] = Field(None, description="ONCOLOGY: Geographic region distribution")
    
    # ONCOLOGY: Performance status (NEW)
    smokingStatus: Optional[Dict[str, float]] = Field(None, description="ONCOLOGY: Smoking status (e.g., {'Current': 20.0, 'Former': 60.0, 'Never': 20.0})")
    ecogPerformanceStatus: Optional[Dict[str, float]] = Field(None, description="ONCOLOGY: ECOG PS (e.g., {'0': 40.0, '1': 60.0})")
    karnofskyPerformanceStatus: Optional[Dict[str, float]] = Field(None, description="ONCOLOGY: KPS distribution")
    
    # ONCOLOGY: Tumor characteristics (NEW)
    histology: Optional[Dict[str, float]] = Field(None, description="ONCOLOGY: Histology subtypes (e.g., {'Squamous': 29.1, 'Non-squamous': 69.6})")
    tumorStage: Optional[Dict[str, float]] = Field(None, description="ONCOLOGY: Stage distribution (e.g., {'Stage IV': 100.0})")
    diseaseStatus: Optional[Dict[str, float]] = Field(None, description="ONCOLOGY: e.g., {'Metastatic': 100.0, 'Locally advanced': 0})")
    
    # ONCOLOGY: Biomarkers (NEW)
    pdl1Expression: Optional[Dict[str, float]] = Field(None, description="ONCOLOGY: PD-L1 TPS (e.g., {'<1%': 30.0, '1-49%': 40.0, '≥50%': 30.0})")
    pdl1ExpressionMedian: Optional[float] = Field(None, description="ONCOLOGY: Median PD-L1 TPS %")
    tumorMutationalBurden: Optional[Dict[str, float]] = Field(None, description="ONCOLOGY: TMB distribution (e.g., {'Low': 60.0, 'High': 40.0})")
    tmbMedian: Optional[float] = Field(None, description="ONCOLOGY: Median TMB (mutations/Mb)")
    driverMutations: Optional[Dict[str, float]] = Field(None, description="ONCOLOGY: Driver mutations (e.g., {'KRAS': 25.0, 'EGFR': 0, 'ALK': 0})")
    microsatelliteInstability: Optional[Dict[str, float]] = Field(None, description="ONCOLOGY: MSI status (e.g., {'MSI-H': 5.0, 'MSS': 95.0})")
    
    # ONCOLOGY: Prior treatments (NEW)
    priorLinesOfTherapy: Optional[Dict[str, float]] = Field(None, description="ONCOLOGY: Prior lines (e.g., {'1': 80.0, '2': 20.0})")
    priorChemotherapyPercent: Optional[float] = Field(None, description="ONCOLOGY: % with prior chemotherapy")
    priorPlatinumPercent: Optional[float] = Field(None, description="ONCOLOGY: % with prior platinum")
    priorPemetrexedPercent: Optional[float] = Field(None, description="ONCOLOGY: % with prior pemetrexed")
    priorTaxanePercent: Optional[float] = Field(None, description="ONCOLOGY: % with prior taxane")
    priorImmunotherapyPercent: Optional[float] = Field(None, description="ONCOLOGY: % with prior ICB/immunotherapy")
    priorICBStatusDistribution: Optional[Dict[str, float]] = Field(None, description="ONCOLOGY: ICB status (e.g., {'ICB-naive': 88.6, 'ICB-pretreated': 11.4})")
    priorICBAgents: Optional[Dict[str, float]] = Field(None, description="ONCOLOGY: Prior ICB agents (e.g., {'Nivolumab': 66.7, 'Pembrolizumab': 22.2})")
    priorTargetedTherapyPercent: Optional[float] = Field(None, description="ONCOLOGY: % with prior targeted therapy")
    priorRadiationPercent: Optional[float] = Field(None, description="ONCOLOGY: % with prior radiation")
    priorSurgeryPercent: Optional[float] = Field(None, description="ONCOLOGY: % with prior surgery")
    
    # ONCOLOGY: Disease sites (NEW)
    metastaticSites: Optional[Dict[str, float]] = Field(None, description="ONCOLOGY: Metastatic sites (e.g., {'Lung': 70.0, 'Liver': 30.0, 'Brain': 10.0})")
    numberOfMetastaticSites: Optional[Dict[str, float]] = Field(None, description="ONCOLOGY: Number of sites (e.g., {'1': 40.0, '2': 35.0, '≥3': 25.0})")
    brainMetastasesPercent: Optional[float] = Field(None, description="ONCOLOGY: % with brain metastases (treated/untreated)")
    liverMetastasesPercent: Optional[float] = Field(None, description="ONCOLOGY: % with liver metastases")
    boneMetastasesPercent: Optional[float] = Field(None, description="ONCOLOGY: % with bone metastases")
    
    # ONCOLOGY: Lab values at baseline (NEW)
    baselineHemoglobinMean: Optional[float] = Field(None, description="ONCOLOGY: Mean hemoglobin (g/dL)")
    baselineNeutrophilsMean: Optional[float] = Field(None, description="ONCOLOGY: Mean ANC (cells/mm³)")
    baselinePlateletsMedian: Optional[float] = Field(None, description="ONCOLOGY: Median platelets (cells/mm³)")
    baselineLDHElevatedPercent: Optional[float] = Field(None, description="ONCOLOGY: % with elevated LDH")
    baselineAlbuminMean: Optional[float] = Field(None, description="ONCOLOGY: Mean albumin (g/dL)")
    
    # SOURCE REFERENCES: Map of field names to PDF locations
    sourceReferences: Optional[Dict[str, str]] = Field(None, description="PDF location references for demographics fields (e.g., {'ageMedianYears': 'Page 3, Table 1', 'ecogPerformanceStatus': 'Page 5, Baseline Characteristics'})")


class EfficacySummary(BaseModel):
    # RA/autoimmune specific (keep for backward compatibility)
    acr20Week12Percent: Optional[float] = Field(None, description="RA trials only: ACR20 at week 12")
    acr20Week24Percent: Optional[float] = Field(None, description="RA trials only: ACR20 at week 24")
    acr50Week12Percent: Optional[float] = Field(None, description="RA trials only: ACR50 at week 12")
    acr50Week24Percent: Optional[float] = Field(None, description="RA trials only: ACR50 at week 24")
    acr70Week12Percent: Optional[float] = Field(None, description="RA trials only: ACR70 at week 12")
    acr70Week24Percent: Optional[float] = Field(None, description="RA trials only: ACR70 at week 24")
    das28CRPRemissionWeek24Percent: Optional[float] = Field(None, description="RA trials only: DAS28-CRP remission")
    cdaiRemissionWeek24Percent: Optional[float] = Field(None, description="RA trials only: CDAI remission")
    haqdiChangeWeek24: Optional[float] = Field(None, description="RA trials only: HAQ-DI change from baseline")
    
    # ONCOLOGY: Tumor response (RECIST) (ENHANCED)
    overallResponseRatePercent: Optional[float] = Field(None, description="ONCOLOGY: ORR = CR + PR")
    overallResponseRate_CI: Optional[str] = Field(None, description="ONCOLOGY: ORR confidence interval")
    completeResponsePercent: Optional[float] = Field(None, description="ONCOLOGY: CR rate")
    partialResponsePercent: Optional[float] = Field(None, description="ONCOLOGY: PR rate")
    stableDiseasePercent: Optional[float] = Field(None, description="ONCOLOGY: SD rate")
    diseaseControlRatePercent: Optional[float] = Field(None, description="ONCOLOGY: DCR = CR + PR + SD")
    diseaseControlRate_CI: Optional[str] = Field(None, description="ONCOLOGY: DCR confidence interval")
    progressiveDiseasePercent: Optional[float] = Field(None, description="ONCOLOGY: PD rate")
    notEvaluablePercent: Optional[float] = Field(None, description="ONCOLOGY: % not evaluable for response")
    
    # ONCOLOGY: Response by subgroup (NEW)
    orrByICBStatus: Optional[Dict[str, float]] = Field(None, description="ONCOLOGY: ORR by ICB status (e.g., {'ICB-naive': 26.0, 'ICB-pretreated': 44.4})")
    orrByHistology: Optional[Dict[str, float]] = Field(None, description="ONCOLOGY: ORR by histology (e.g., {'Squamous': 30.0, 'Non-squamous': 25.0})")
    orrByPDL1: Optional[Dict[str, float]] = Field(None, description="ONCOLOGY: ORR by PD-L1 (e.g., {'<1%': 15.0, '≥1%': 35.0})")
    dcrByICBStatus: Optional[Dict[str, float]] = Field(None, description="ONCOLOGY: DCR by ICB status")
    
    # ONCOLOGY: Response characteristics (NEW)
    medianTimeToResponseMonths: Optional[float] = Field(None, description="ONCOLOGY: Median time from treatment to response")
    medianDurationOfResponseMonths: Optional[float] = Field(None, description="ONCOLOGY: Median DOR for responders")
    medianDOR_CI: Optional[str] = Field(None, description="ONCOLOGY: DOR confidence interval")
    
    # ONCOLOGY: Progression-Free Survival (ENHANCED)
    medianPFSMonths: Optional[float] = Field(None, description="ONCOLOGY: Median PFS (investigator-assessed)")
    medianPFS_CI: Optional[str] = Field(None, description="ONCOLOGY: PFS 95% CI")
    pfs6MonthPercent: Optional[float] = Field(None, description="ONCOLOGY: PFS rate at 6 months")
    pfs12MonthPercent: Optional[float] = Field(None, description="ONCOLOGY: PFS rate at 12 months")
    pfs18MonthPercent: Optional[float] = Field(None, description="ONCOLOGY: PFS rate at 18 months")
    pfs24MonthPercent: Optional[float] = Field(None, description="ONCOLOGY: PFS rate at 24 months")
    
    # ONCOLOGY: PFS by subgroup (NEW)
    pfsByICBStatus: Optional[Dict[str, str]] = Field(None, description="ONCOLOGY: Median PFS by ICB status (e.g., {'ICB-naive': '4.4 (2.96-5.68)', 'ICB-pretreated': '6.9 (1.38-NE)'})")
    pfsByHistology: Optional[Dict[str, str]] = Field(None, description="ONCOLOGY: Median PFS by histology")
    pfsByPDL1: Optional[Dict[str, str]] = Field(None, description="ONCOLOGY: Median PFS by PD-L1 status")
    pfsHazardRatio: Optional[float] = Field(None, description="ONCOLOGY: PFS hazard ratio (vs control)")
    pfsHR_CI: Optional[str] = Field(None, description="ONCOLOGY: PFS HR confidence interval")
    pfsPValue: Optional[float] = Field(None, description="ONCOLOGY: PFS p-value")
    
    # ONCOLOGY: Overall Survival (ENHANCED)
    medianOSMonths: Optional[float] = Field(None, description="ONCOLOGY: Median OS")
    medianOS_CI: Optional[str] = Field(None, description="ONCOLOGY: OS 95% CI")
    os6MonthPercent: Optional[float] = Field(None, description="ONCOLOGY: OS rate at 6 months")
    os12MonthPercent: Optional[float] = Field(None, description="ONCOLOGY: OS rate at 12 months")
    os18MonthPercent: Optional[float] = Field(None, description="ONCOLOGY: OS rate at 18 months")
    os24MonthPercent: Optional[float] = Field(None, description="ONCOLOGY: OS rate at 24 months")
    os36MonthPercent: Optional[float] = Field(None, description="ONCOLOGY: OS rate at 36 months")
    
    # ONCOLOGY: OS by subgroup (NEW)
    osByICBStatus: Optional[Dict[str, str]] = Field(None, description="ONCOLOGY: Median OS by ICB status (e.g., {'ICB-naive': '9.9 (7.52-12.94)', 'ICB-pretreated': 'NE'})")
    osByHistology: Optional[Dict[str, str]] = Field(None, description="ONCOLOGY: Median OS by histology")
    osByPDL1: Optional[Dict[str, str]] = Field(None, description="ONCOLOGY: Median OS by PD-L1 status")
    osHazardRatio: Optional[float] = Field(None, description="ONCOLOGY: OS hazard ratio (vs control)")
    osHR_CI: Optional[str] = Field(None, description="ONCOLOGY: OS HR confidence interval")
    osPValue: Optional[float] = Field(None, description="ONCOLOGY: OS p-value")
    
    # ONCOLOGY: Tumor burden change (NEW)
    medianPercentChangeInTumorSize: Optional[float] = Field(None, description="ONCOLOGY: Median % change from baseline in target lesion sum")
    tumorShrinkageAnyPercent: Optional[float] = Field(None, description="ONCOLOGY: % with any tumor shrinkage")
    tumorShrinkage30PercentOrMorePercent: Optional[float] = Field(None, description="ONCOLOGY: % with ≥30% tumor shrinkage")
    
    # DERMATOLOGY: Quality of Life Measures (NEW)
    cdqliChangeWeek8: Optional[float] = Field(None, description="DERMATOLOGY: CDLQI (Children's Dermatology Life Quality Index) change from baseline at week 8")
    cdqliChangeWeek8_PValue: Optional[float] = Field(None, description="DERMATOLOGY: P-value for CDLQI change at week 8")
    cdqliChangeWeek52: Optional[float] = Field(None, description="DERMATOLOGY: CDLQI change from baseline at week 52")
    dlqiChangeWeek8: Optional[float] = Field(None, description="DERMATOLOGY: DLQI (Dermatology Life Quality Index) change from baseline at week 8")
    dlqiChangeWeek8_PValue: Optional[float] = Field(None, description="DERMATOLOGY: P-value for DLQI change at week 8")
    dlqiChangeWeek52: Optional[float] = Field(None, description="DERMATOLOGY: DLqi change from baseline at week 52")
    promisSleep8aChangeWeek8: Optional[float] = Field(None, description="DERMATOLOGY: PROMIS Sleep-Related Impairment (8a) change from baseline at week 8")
    promisSleep8aChangeWeek8_PValue: Optional[float] = Field(None, description="DERMATOLOGY: P-value for PROMIS 8a change at week 8")
    promisSleep8bChangeWeek8: Optional[float] = Field(None, description="DERMATOLOGY: PROMIS Sleep Disturbance (8b) change from baseline at week 8")
    promisSleep8bChangeWeek8_PValue: Optional[float] = Field(None, description="DERMATOLOGY: P-value for PROMIS 8b change at week 8")
    poemChangeWeek8: Optional[float] = Field(None, description="DERMATOLOGY: POEM (Patient-Oriented Eczema Measure) change from baseline at week 8")
    poemChangeWeek8_PValue: Optional[float] = Field(None, description="DERMATOLOGY: P-value for POEM change at week 8")
    
    # STATISTICAL SIGNIFICANCE: P-values for all comparisons (NEW)
    igaTSPValueWeek8: Optional[float] = Field(None, description="P-value for IGA-TS comparison at week 8")
    easi75PValueWeek8: Optional[float] = Field(None, description="P-value for EASI-75 comparison at week 8")
    nrs4PValueWeek8: Optional[float] = Field(None, description="P-value for NRS4 comparison at week 8")
    nrs2TimeToResponsePValue: Optional[float] = Field(None, description="P-value for time to NRS2 response comparison")
    nrs2ByDay3PValue: Optional[float] = Field(None, description="P-value for NRS2 achievement by day 3 comparison")
    otherStatisticalPValues: Optional[Dict[str, float]] = Field(None, description="Other statistical p-values (e.g., {'CDLQI Week 8': 0.0012, 'DLQI Week 8': 0.06})")
    
    # ADULT COMPARISON DATA (NEW)
    adultComparisonData: Optional[Dict[str, Any]] = Field(None, description="Adult comparison data (e.g., {'18-64 years': {'IGA-TS Week 8': 52.2, 'N': 356}, '≥65 years': {'IGA-TS Week 8': 60.5, 'N': 38}})")
    
    # DETAILED TIMING DATA (NEW)
    timeToResponseByDay: Optional[Dict[str, float]] = Field(None, description="Response rates by day (e.g., {'Day 2': 15.2, 'Day 3': 45.2, 'Day 7': 52.1})")
    dailyItchNRSChange: Optional[Dict[str, float]] = Field(None, description="Daily itch NRS changes from baseline (e.g., {'Day 2': -1.2, 'Day 3': -1.8, 'Day 7': -2.5})")
    
    # SOURCE REFERENCES: Map of field names to PDF locations
    sourceReferences: Optional[Dict[str, str]] = Field(None, description="PDF location references for efficacy fields (e.g., {'overallResponseRatePercent': 'Page 5, Table 1', 'medianPFSMonths': 'Page 12, Results section'})")


class AdverseEventCount(BaseModel):
    count: Optional[int] = None
    percent: Optional[float] = None
    eaerPer100PY: Optional[float] = Field(None, description="Event rate per 100 patient-years")
    source: Optional[str] = Field(None, description="PDF location reference (e.g., 'Page 5, Table 2' or 'Page 12, Safety section')")


class SafetySummary(BaseModel):
    # General safety metrics
    anyAdverseEventsPercent: Optional[float] = Field(None, description="% with any AE")
    seriousAdverseEvents: Optional[AdverseEventCount] = Field(None, description="SAEs")
    
    # ONCOLOGY: Treatment-emergent AEs (NEW)
    teaes: Optional[AdverseEventCount] = Field(None, description="ONCOLOGY: Treatment-emergent AEs (any grade)")
    teaesGrade34: Optional[AdverseEventCount] = Field(None, description="ONCOLOGY: Grade 3-4 TEAEs")
    teaesGrade5: Optional[AdverseEventCount] = Field(None, description="ONCOLOGY: Grade 5 (fatal) TEAEs")
    seriousTEAEs: Optional[AdverseEventCount] = Field(None, description="ONCOLOGY: Serious TEAEs")
    treatmentRelatedAEs: Optional[AdverseEventCount] = Field(None, description="ONCOLOGY: Treatment-related AEs")
    treatmentRelatedAEsGrade34: Optional[AdverseEventCount] = Field(None, description="ONCOLOGY: Grade 3-4 treatment-related AEs")
    treatmentRelatedGrade5AEs: Optional[AdverseEventCount] = Field(None, description="ONCOLOGY: Fatal treatment-related AEs")
    
    # Infections
    infections: Optional[AdverseEventCount] = None
    seriousInfections: Optional[AdverseEventCount] = None
    herpesZoster: Optional[AdverseEventCount] = Field(None, description="RA trials: Herpes zoster infections")
    
    # ONCOLOGY: Common AEs (NEW)
    mostCommonAEs: Optional[Dict[str, float]] = Field(None, description="ONCOLOGY: Most common AEs (e.g., {'Asthenia': 46.2, 'Diarrhea': 34.6, 'Decreased appetite': 33.3})")
    mostCommonGrade34AEs: Optional[Dict[str, float]] = Field(None, description="ONCOLOGY: Most common grade 3-4 AEs (e.g., {'Asthenia': 12.8, 'Dyspnea': 7.7})")
    
    # ONCOLOGY: Immune-related AEs (NEW)
    immuneRelatedAEs: Optional[AdverseEventCount] = Field(None, description="ONCOLOGY: Any immune-related AEs (irAEs)")
    immuneRelatedAEsGrade34: Optional[AdverseEventCount] = Field(None, description="ONCOLOGY: Grade 3-4 irAEs")
    immuneRelatedAEsDetailed: Optional[Dict[str, float]] = Field(None, description="ONCOLOGY: Specific irAEs (e.g., {'Pneumonitis': 1.3, 'Rash': 2.6, 'Adrenal insufficiency': 3.8})")
    pneumonitis: Optional[AdverseEventCount] = Field(None, description="ONCOLOGY: Pneumonitis (any grade)")
    pneumonitisGrade34: Optional[AdverseEventCount] = Field(None, description="ONCOLOGY: Grade 3-4 pneumonitis")
    colitis: Optional[AdverseEventCount] = Field(None, description="ONCOLOGY: Colitis/diarrhea (immune-related)")
    hepatitis: Optional[AdverseEventCount] = Field(None, description="ONCOLOGY: Hepatitis (immune-related)")
    endocrinopathies: Optional[Dict[str, float]] = Field(None, description="ONCOLOGY: Endocrine irAEs (e.g., {'Hypothyroidism': 6.4, 'Hyperthyroidism': 2.6, 'Adrenal insufficiency': 3.8})")
    dermatologicAEs: Optional[Dict[str, float]] = Field(None, description="ONCOLOGY: Skin AEs (e.g., {'Rash': 2.6, 'Dermatitis': 10.3})")
    
    # ONCOLOGY: Chemotherapy-related AEs (NEW)
    peripheralNeuropathy: Optional[AdverseEventCount] = Field(None, description="ONCOLOGY: Peripheral neuropathy (any grade)")
    peripheralNeuropathyGrade34: Optional[AdverseEventCount] = Field(None, description="ONCOLOGY: Grade 3-4 peripheral neuropathy")
    
    # Treatment discontinuation and modifications
    discontinuationDueToAEsPercent: Optional[float] = Field(None, description="% discontinued due to AEs")
    discontinuationDueToLackOfEfficacyPercent: Optional[float] = Field(None, description="% discontinued due to lack of efficacy")
    discontinuationDueToProgressionPercent: Optional[float] = Field(None, description="ONCOLOGY: % discontinued due to disease progression")
    
    # ONCOLOGY: Dose modifications (NEW)
    doseReductionsPercent: Optional[float] = Field(None, description="ONCOLOGY: % with dose reductions")
    doseDelaysPercent: Optional[float] = Field(None, description="ONCOLOGY: % with dose delays")
    doseInterruptionsPercent: Optional[float] = Field(None, description="ONCOLOGY: % with dose interruptions")
    
    # Deaths and serious events
    deaths: Optional[AdverseEventCount] = Field(None, description="Deaths during study")
    deathsDueToAEs: Optional[AdverseEventCount] = Field(None, description="ONCOLOGY: Deaths attributed to AEs")
    deathsDueToProgression: Optional[AdverseEventCount] = Field(None, description="ONCOLOGY: Deaths due to disease progression")
    deathsCausesDetailed: Optional[Dict[str, int]] = Field(None, description="ONCOLOGY: Specific causes of fatal AEs (e.g., {'Pneumonitis': 1, 'Pulmonary hemorrhage': 1})")
    
    # Cardiovascular events
    mace: Optional[AdverseEventCount] = Field(None, description="Major adverse cardiovascular events")
    vte: Optional[AdverseEventCount] = Field(None, description="Venous thromboembolism")
    arterialThromboembolicEvents: Optional[AdverseEventCount] = Field(None, description="ONCOLOGY: Arterial thrombotic events")
    
    # ONCOLOGY: Other serious events (NEW)
    malignanciesExcludingNMSC: Optional[AdverseEventCount] = Field(None, description="Secondary malignancies (excluding non-melanoma skin cancer)")
    hemorrhage: Optional[AdverseEventCount] = Field(None, description="ONCOLOGY: Hemorrhagic events")
    hemorrhageGrade34: Optional[AdverseEventCount] = Field(None, description="ONCOLOGY: Grade 3-4 hemorrhage")
    
    # ONCOLOGY: Hematologic toxicities (ENHANCED)
    grade34LymphopeniaPercent: Optional[float] = Field(None, description="ONCOLOGY: Grade 3-4 lymphopenia")
    grade34NeutropeniaPercent: Optional[float] = Field(None, description="ONCOLOGY: Grade 3-4 neutropenia")
    febrileNeutropeniaPercent: Optional[float] = Field(None, description="ONCOLOGY: Febrile neutropenia")
    grade34AnemiaPercent: Optional[float] = Field(None, description="ONCOLOGY: Grade 3-4 anemia")
    grade34ThrombocytopeniaPercent: Optional[float] = Field(None, description="ONCOLOGY: Grade 3-4 thrombocytopenia")
    
    # ONCOLOGY: Lab abnormalities (NEW)
    grade34ASTElevation: Optional[float] = Field(None, description="ONCOLOGY: Grade 3-4 AST elevation")
    grade34ALTElevation: Optional[float] = Field(None, description="ONCOLOGY: Grade 3-4 ALT elevation")
    grade34BilirubinElevation: Optional[float] = Field(None, description="ONCOLOGY: Grade 3-4 bilirubin elevation")
    grade34CreatinineElevation: Optional[float] = Field(None, description="ONCOLOGY: Grade 3-4 creatinine elevation")
    
    # LABORATORY PARAMETERS: Beyond grade 3-4 (NEW)
    lipidLevels: Optional[Dict[str, Any]] = Field(None, description="Lipid levels (e.g., {'Total cholesterol': {'baseline': 180, 'week 8': 185}, 'LDL': {'baseline': 120, 'week 8': 125}})")
    liverEnzymes: Optional[Dict[str, Any]] = Field(None, description="Liver enzyme levels (e.g., {'AST': {'baseline': 25, 'week 8': 28}, 'ALT': {'baseline': 30, 'week 8': 32}})")
    hematologicParameters: Optional[Dict[str, Any]] = Field(None, description="Hematologic parameters (e.g., {'Hemoglobin': {'baseline': 14.2, 'week 8': 14.0}, 'Neutrophils': {'baseline': 3.5, 'week 8': 3.2}})")
    otherLaboratoryData: Optional[Dict[str, Any]] = Field(None, description="Other laboratory parameters reported in the study")
    
    # SOURCE REFERENCES: Map of field names to PDF locations
    sourceReferences: Optional[Dict[str, str]] = Field(None, description="PDF location references for safety fields (e.g., {'mostCommonAEs': 'Page 8, Table 2', 'teaesGrade34': 'Page 12, Safety section'})")


class TreatmentExposure(BaseModel):
    """ONCOLOGY: Treatment exposure metrics (NEW)"""
    medianNumberOfCycles: Optional[float] = Field(None, description="ONCOLOGY: Median treatment cycles received")
    cyclesRange: Optional[str] = Field(None, description="ONCOLOGY: Range of cycles (e.g., '1-21')")
    medianTreatmentDurationWeeks: Optional[float] = Field(None, description="ONCOLOGY: Median treatment duration in weeks")
    treatmentDurationRange: Optional[str] = Field(None, description="ONCOLOGY: Treatment duration range")
    medianCumulativeDose: Optional[Dict[str, str]] = Field(None, description="ONCOLOGY: Median cumulative dose per agent (e.g., {'nab-Paclitaxel': '1250 mg/m²', 'Durvalumab': '6750 mg'})")
    doseIntensity: Optional[Dict[str, str]] = Field(None, description="ONCOLOGY: Dose intensity per agent (e.g., {'nab-Paclitaxel': '60 mg/m²/week'})")
    relativeDoseIntensity: Optional[Dict[str, float]] = Field(None, description="ONCOLOGY: RDI as % of planned dose (e.g., {'nab-Paclitaxel': 85.5})")
    patientsCompletingPlannedTherapyPercent: Optional[float] = Field(None, description="ONCOLOGY: % completing all planned cycles")
    
    # SOURCE REFERENCES: Map of field names to PDF locations
    sourceReferences: Optional[Dict[str, str]] = Field(None, description="PDF location references for treatment exposure fields (e.g., {'medianNumberOfCycles': 'Page 5, Table 1', 'medianCumulativeDose': 'Page 12, Treatment section'})")


class TreatmentArmSummary(BaseModel):
    # Intervention details
    armName: str
    description: Optional[str] = None
    mechanismOfAction: Optional[str] = None
    routeOfAdministration: Optional[str] = None
    dosingFrequency: Optional[str] = None
    
    # ONCOLOGY: Detailed dosing (NEW)
    dosingScheduleDetailed: Optional[str] = Field(None, description="ONCOLOGY: Detailed dosing (e.g., 'nab-P 100 mg/m² days 1,8; Durvalumab 1,125 mg day 15 q21d')")
    cycleDurationDays: Optional[int] = Field(None, description="ONCOLOGY: Cycle length in days (e.g., 21)")
    maxCyclesAllowed: Optional[int] = Field(None, description="ONCOLOGY: Maximum cycles allowed (or null if until progression)")
    allowedConcomitantMedications: Optional[List[str]] = Field(None, description="ONCOLOGY: Allowed supportive care (e.g., ['G-CSF', 'Antiemetics'])")
    prohibitedConcomitantMedications: Optional[List[str]] = Field(None, description="ONCOLOGY: Prohibited meds (e.g., ['Corticosteroids >10mg/day'])")
    
    # Sample size
    nRandomized: Optional[int] = None
    nTreated: Optional[int] = None
    patientYearsExposure: Optional[float] = Field(None, description="Patient-years of exposure")
    
    # ONCOLOGY: Treatment exposure (NEW)
    treatmentExposure: Optional[TreatmentExposure] = Field(None, description="ONCOLOGY: Detailed treatment exposure metrics")
    
    # Demographics and baseline
    demographics: Optional[BaselineDemographics] = None
    
    # Outcomes
    efficacy: Optional[EfficacySummary] = None
    safety: Optional[SafetySummary] = None
    
    # ONCOLOGY: Disposition (NEW)
    discontinuationReasons: Optional[Dict[str, float]] = Field(None, description="ONCOLOGY: Reasons for discontinuation (e.g., {'Progressive disease': 46.2, 'Death': 15.4, 'AEs': 5.1})")
    discontinuationReasonsDuringLTS: Optional[Dict[str, float]] = Field(None, description="Discontinuation reasons during long-term safety period")
    noncompliancePercent: Optional[float] = Field(None, description="% noncompliance with study drug")
    lostToFollowUpPercent: Optional[float] = Field(None, description="% lost to follow-up")
    lostToFollowUpByPeriod: Optional[Dict[str, float]] = Field(None, description="Lost to follow-up by period (e.g., {'VC Period': 2.2, 'LTS Period': 3.8})")
    ongoingTreatmentPercent: Optional[float] = Field(None, description="ONCOLOGY: % still on treatment at data cutoff")
    completedStudyPercent: Optional[float] = Field(None, description="ONCOLOGY: % completed study per protocol")
    
    # PHARMACOKINETIC DATA (NEW)
    pharmacokineticData: Optional[Dict[str, Any]] = Field(None, description="PK data (e.g., {'meanTroughSteadyStateWeek12': 27.2, 'meanTroughSteadyStateWeek12_SD': 55.7, 'meanTroughSteadyStateWeek52': 15.5, 'meanTroughSteadyStateWeek52_SD': 31.5, 'concentrationAtHZOnset': 34.6, 'safetyThreshold': 281, 'safetyThresholdDescription': 'JAK-related myelosuppression threshold'})")
    
    # STUDY METHODOLOGY DETAILS (NEW)
    statisticalMethods: Optional[List[str]] = Field(None, description="Statistical methods used (e.g., ['Logistic regression', 'ANOVA', 'ANCOVA', 'Log-rank test'])")
    rescueTreatmentProtocol: Optional[str] = Field(None, description="Rescue treatment protocols if any")
    exclusionCriteria: Optional[List[str]] = Field(None, description="Key exclusion criteria")
    inclusionCriteria: Optional[List[str]] = Field(None, description="Key inclusion criteria")
    countriesConducted: Optional[List[str]] = Field(None, description="Specific countries where study was conducted")
    
    # SOURCE REFERENCES: Map of field names to PDF locations
    sourceReferences: Optional[Dict[str, str]] = Field(None, description="PDF location references for treatment arm fields (e.g., {'armName': 'Page 1, Title', 'discontinuationReasons': 'Page 5, Patients section'})")


class MetadataResponse(BaseModel):
    studyMetadata: StudyMetadata
    treatmentArms: List[TreatmentArmSummary]


# ============================================================================
# COMBINED FINAL SCHEMA
# ============================================================================

class CombinedClinicalTrialData(BaseModel):
    studyMetadata: StudyMetadata
    treatmentArms: List[TreatmentArmSummary]
    detailedOutcomeMeasures: List[OutcomeMeasure]


class FinalResponse(BaseModel):
    clinicalTrialData: CombinedClinicalTrialData


# ============================================================================
# TWO-PASS EXTRACTOR (UPDATED PROMPTS)
# ============================================================================

class ClinicalTrialExtractor:
    
    def __init__(self, llm_provider: Literal["gemini", "openai", "anthropic"] = "gemini", model_name: str = "gemini-2.5-pro", api_key: Optional[str] = None):
        self.llm_provider = llm_provider
        self.model_name = model_name
        
        try:
            pipeline_options = PdfPipelineOptions()
            pipeline_options.do_ocr = True
            pipeline_options.do_table_structure = True
            
            pdf_format_option = PdfFormatOption(pipeline_options=pipeline_options, backend=PyPdfiumDocumentBackend)
            
            self.doc_converter = DocumentConverter(format_options={InputFormat.PDF: pdf_format_option})
            self.docling_available = True
            print("✓ Docling initialized")
        except Exception as e:
            print(f"⚠️  Docling failed: {e}")
            self.docling_available = False
        
        if llm_provider == "gemini":
            genai.configure(api_key=api_key or os.getenv("GOOGLE_API_KEY"))
            self.genai_client = genai.GenerativeModel(model_name=model_name)
            # Gemini doesn't work with instructor patch directly
            # We'll handle structured output manually
            self.llm_client = None  # Will handle manually
        elif llm_provider == "openai":
            from openai import OpenAI
            client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))
            self.llm_client = instructor.from_openai(client)
        elif llm_provider == "anthropic":
            from anthropic import Anthropic
            client = Anthropic(api_key=api_key or os.getenv("ANTHROPIC_API_KEY"))
            self.llm_client = instructor.from_anthropic(client)
    
    def parse_pdf_multimodal(self, pdf_path: str) -> dict:
        if self.docling_available:
            try:
                print("   📄 Using Docling...")
                result = self.doc_converter.convert(pdf_path)
                markdown_text = result.document.export_to_markdown()
                tables = []
                for table in result.document.tables:
                    try:
                        tables.append({"data": table.export_to_dataframe(), "caption": getattr(table, 'caption', None)})
                    except:
                        pass
                if markdown_text or tables:
                    print(f"   ✓ Docling: {len(tables)} tables, {len(markdown_text)} chars")
                    return {"markdown": markdown_text, "tables": tables, "metadata": {}, "method": "docling"}
            except:
                pass
        
        try:
            print("   📄 Using PyMuPDF4LLM...")
            import pymupdf4llm
            md_text = pymupdf4llm.to_markdown(pdf_path)
            if md_text:
                print(f"   ✓ PyMuPDF4LLM: {len(md_text)} chars")
                return {"markdown": md_text, "tables": [], "metadata": {}, "method": "pymupdf4llm"}
        except:
            pass
        
        try:
            print("   📄 Using basic PyMuPDF...")
            doc = fitz.open(pdf_path)
            text_content = ""
            for page in doc:
                text_content += page.get_text() + "\n\n"
            doc.close()
            if text_content:
                print(f"   ✓ PyMuPDF: {len(text_content)} chars")
                return {"markdown": text_content, "tables": [], "metadata": {}, "method": "pymupdf_basic"}
        except:
            pass
        
        return {"markdown": "", "tables": [], "metadata": {}, "method": "none"}
    
    def extract_images_from_pdf(self, pdf_path: str) -> List[dict]:
        doc = fitz.open(pdf_path)
        images = []
        for page_num in range(len(doc)):
            page = doc[page_num]
            for img_index, img in enumerate(page.get_images()):
                try:
                    xref = img[0]
                    base_image = doc.extract_image(xref)
                    images.append({"page": page_num + 1, "type": "embedded", "ext": base_image["ext"], "base64": base64.b64encode(base_image["image"]).decode()})
                except:
                    pass
        doc.close()
        return images
    
    def convert_pages_to_images(self, pdf_path: str, max_pages: int = 20) -> List[dict]:
        doc = fitz.open(pdf_path)
        page_images = []
        num_pages = min(len(doc), max_pages)
        print(f"   🖼️  Converting {num_pages} pages...")
        for page_num in range(num_pages):
            page = doc[page_num]
            pix = page.get_pixmap(dpi=200)
            page_images.append({"page": page_num + 1, "type": "page_render", "ext": "png", "base64": base64.b64encode(pix.tobytes("png")).decode()})
        doc.close()
        return page_images
    
    def extract_pass1_detailed_outcomes(self, markdown_content: str, tables: List[dict], images: List[dict], page_images: List[dict] = None, max_images: int = 20) -> DetailedOutcomesResponse:
        
        table_info = ""
        if tables:
            table_info = "\n\n## EXTRACTED TABLES:\n"
            for idx, table in enumerate(tables):
                table_info += f"\n### Table {idx + 1}\n"
                if table.get('caption'):
                    table_info += f"Caption: {table['caption']}\n"
                try:
                    table_info += table['data'].to_markdown() + "\n"
                except:
                    table_info += str(table['data']) + "\n"
        
        context = f"""# PASS 1: DETAILED OUTCOME MEASURES EXTRACTION

## DOCUMENT TEXT
{markdown_content}

{table_info}

---

## EXTRACTION TASK:

Extract ALL outcome measures with EVERY subgroup analysis.

**OUTPUT STRUCTURE EXAMPLE:**

{{
  "nodes": [
    {{
      "id": "1",
      "type": "OutcomeMeasures",
      "properties": {{
        "measures": [
          {{
            "title": "Progression-Free Survival - Overall Population",
            "type": "Primary",
            "description": "Median PFS for overall population",
            "timeFrame": "From treatment initiation to disease progression or death",
            "source": "Page 12, Results section, Figure 2",
            "groups": [
              {{
                "title": "Overall",
                "description": "All treated patients",
                "participantsAnalyzed": 79,
                "data": {{
                  "measureType": "Median",
                  "dispersionType": "95ConfidenceInterval",
                  "value": "4.5",
                  "dispersionValue": "3.45-5.88",
                  "unitOfMeasure": "months",
                  "source": "Page 12, Table 3, PFS row"
                }}
              }}
            ],
            "statisticalAnalyses": [
              {{
                "comparisonGroups": ["Treatment", "Control"],
                "method": "Log-rank test",
                "pValue": 0.023,
                "source": "Page 12, Results section, Table 3"
              }}
            ]
          }}
        ]
      }}
    }}
  ]
}}

**CRITICAL RULES:**
1. Create SEPARATE nodes for each distinct outcome/subgroup analysis
2. For survival outcomes: measureType="Median", unitOfMeasure="months"
3. For response rates: measureType="Number", unitOfMeasure="%"
4. For 95% CI: dispersionType="95ConfidenceInterval"
5. Extract participant counts for EVERY group
6. Read Kaplan-Meier curves for survival data
7. **EXTRACT STATISTICAL ANALYSES**: Include p-values, hazard ratios, statistical methods in `statisticalAnalyses` array for each outcome measure when available
8. **DISEASE-AGNOSTIC**: Extract all outcome measures regardless of disease type:
   - Oncology: PFS, OS, ORR, DCR
   - Dermatology: IGA-TS, EASI-50/75/90, itch NRS, CDLQI, DLQI
   - RA: ACR20/50/70, DAS28, HAQ-DI
9. **SOURCE REFERENCES (CRITICAL)**: For EVERY value and measure, extract the PDF location:
   - Include page numbers, section names, table/figure references
   - Format: "Page X, Section Name" or "Page X, Table Y" or "Page X, Figure Y" or "Page X-Y, Results section"
   - Populate `source` field in OutcomeMeasureData, OutcomeMeasure, and StatisticalAnalysis
   - Example: "Page 8, Table 2" or "Page 12-14, Results section, Figure 3"

**CREATE SEPARATE NODES FOR (examples by trial type):**

**ONCOLOGY TRIALS:**
- Node 1: "PFS - Overall" (all patients)
- Node 2: "PFS - ICB Status" (ICB-naive vs ICB-pretreated)
- Node 3: "PFS - Histology" (Squamous vs Non-squamous)
- Node 4: "OS - Overall"
- Node 5: "OS - ICB Status"
- Node 6: "ORR - Overall"
- Node 7: "DCR - ICB Status"
- Node 8: "CR/PR - ICB-naive"

**DERMATOLOGY TRIALS:**
- Node 1: "IGA-TS at Week 8" (treatment vs vehicle)
- Node 2: "EASI-75 at Week 8" (treatment vs vehicle)
- Node 3: "EASI-50 and EASI-90 at Week 8" (treatment vs vehicle)
- Node 4: "Itch NRS4 at Week 8" (treatment vs vehicle)
- Node 5: "Time to Itch NRS2 Response" (treatment vs vehicle)
- Node 6: "Time to Itch NRS4 Response" (treatment vs vehicle)
- Node 7: "IGA-TS by Age Group" (12-17 vs 18-64 vs ≥65 years)
- Node 8: "EASI-75 by Age Group" (12-17 vs 18-64 vs ≥65 years)
- Node 9: "Itch NRS4 by Age Group" (12-17 vs 18-64 vs ≥65 years)
- Node 10: "CDLQI Change at Week 8" (treatment vs vehicle)
- Node 11: "DLQI Change at Week 8" (treatment vs vehicle)
- Node 12: "PROMIS Sleep 8a Change at Week 8" (treatment vs vehicle)
- Node 13: "Itch-Free Days (POEM Q1) at Week 8" (treatment vs vehicle)
- Node 14: "Itch NRS2 Achievement by Day 3" (treatment vs vehicle)

**EXTRACT EVERY VISIBLE OUTCOME AND SUBGROUP. Include statistical analyses (p-values, methods) when available. Include source references for every value (page numbers, section names, table/figure references).**
"""
        
        messages = [
            {"role": "system", "content": """You are an expert clinical trial data extractor for ALL trial types (oncology, dermatology, RA, autoimmune, etc.).

**SCHEMA REQUIREMENTS:**
- Each OutcomeMeasureData MUST have: measureType, dispersionType, value, unitOfMeasure
- For survival data: measureType="Median", unitOfMeasure="months", dispersionType="95ConfidenceInterval"
- For rates/percentages: measureType="Number", unitOfMeasure="%", dispersionType="95ConfidenceInterval" or "NotApplicable"
- For time data: measureType="Median", unitOfMeasure="days" or "weeks" as appropriate
- value: the numerical value as string (e.g., "4.5", "27.8", "-6.0")
- dispersionValue: the confidence interval (e.g., "3.45-5.88", "18.3-39.1") or standard deviation
- Each OutcomeMeasure can have statisticalAnalyses array with p-values, hazard ratios, statistical methods

**STATISTICAL ANALYSES:**
- Extract ALL p-values mentioned for each outcome measure
- Include statistical methods used (e.g., "Logistic regression", "Log-rank test", "ANOVA")
- Include hazard ratios with CIs when reported
- Populate statisticalAnalyses array for each OutcomeMeasure when available

**SOURCE REFERENCES (CRITICAL - REQUIRED):**
- For EVERY value extracted, you MUST include the PDF location reference
- Extract page numbers, section names, table/figure references from the PDF
- Populate `source` field in:
  - OutcomeMeasureData: PDF location for the value (e.g., "Page 5, Table 2")
  - OutcomeMeasure: PDF location for the overall outcome measure (e.g., "Page 8-10, Results section")
  - StatisticalAnalysis: PDF location for p-values and statistical tests (e.g., "Page 12, Table 3")
- Format: "Page X, Section Name" or "Page X, Table Y" or "Page X, Figure Y" or "Page X-Y, Results section"
- This allows users to verify each extracted value by locating it in the PDF

**TASK:**
Create separate nodes for each subgroup analysis. Extract ALL outcome measures regardless of disease type (oncology, dermatology, RA, etc.). Be exhaustive and include statistical analyses WITH SOURCE REFERENCES for every value."""},
            {"role": "user", "content": [{"type": "text", "text": context}]}
        ]
        
        all_images = []
        if images:
            all_images.extend(images[:10])
        if page_images and not markdown_content:
            all_images.extend(page_images[:15])
        elif page_images:
            all_images.extend(page_images[:5])
        
        if all_images:
            print(f"   🖼️  Sending {min(len(all_images), max_images)} images")
            for img in all_images[:max_images]:
                if self.llm_provider == "gemini":
                    # Gemini uses different format - convert base64 to PIL Image or use data URI
                    import io
                    from PIL import Image
                    img_bytes = base64.b64decode(img['base64'])
                    pil_image = Image.open(io.BytesIO(img_bytes))
                    messages[1]["content"].append({"type": "image", "image": pil_image})
                else:
                    messages[1]["content"].append({"type": "image_url", "image_url": {"url": f"data:image/{img['ext']};base64,{img['base64']}", "detail": "high"}})
        
        try:
            print(f"   🤖 PASS 1: Extracting detailed outcomes...")
            if self.llm_provider == "gemini":
                # Gemini API format - build content parts
                system_content = messages[0]["content"] if messages else ""
                content_parts = []
                
                # Add system instruction first
                prompt_text = f"{system_content}\n\n"
                
                # Process user content
                for item in messages[1]["content"]:
                    if item["type"] == "text":
                        prompt_text += item["text"]
                    elif item["type"] == "image":
                        content_parts.append(item["image"])
                
                # Add text prompt at the beginning
                if prompt_text.strip():
                    content_parts.insert(0, prompt_text)
                
                # Generate with structured output using JSON mode
                import json as json_module
                schema_json = json_module.dumps(DetailedOutcomesResponse.model_json_schema(), indent=2)
                enhanced_prompt = f"""{prompt_text}

IMPORTANT: You MUST respond with valid JSON that matches this EXACT schema:
```json
{schema_json}
```

Return ONLY valid JSON, no other text."""
                content_parts[0] = enhanced_prompt
                
                response_raw = self.genai_client.generate_content(
                    content_parts,
                    generation_config=genai.types.GenerationConfig(
                        temperature=0,
                        max_output_tokens=16000,
                        response_mime_type="application/json"
                    )
                )
                
                # Parse and validate against schema
                response_text = response_raw.text.strip()
                # Remove markdown code blocks if present
                if response_text.startswith("```"):
                    response_text = response_text.split("```")[1]
                    if response_text.startswith("json"):
                        response_text = response_text[4:]
                    response_text = response_text.strip()
                
                response_dict = json_module.loads(response_text)
                response = DetailedOutcomesResponse(**response_dict)
                return response
            else:
                response = self.llm_client.chat.completions.create(model=self.model_name, response_model=DetailedOutcomesResponse, messages=messages, max_tokens=16000, temperature=0, max_retries=3)
                return response
        except Exception as e:
            print(f"   ❌ Pass 1 failed: {e}")
            return DetailedOutcomesResponse(nodes=[])
    
    def extract_pass2_metadata_and_arms(self, markdown_content: str, tables: List[dict], images: List[dict], page_images: List[dict] = None, max_images: int = 15) -> MetadataResponse:
        
        table_info = ""
        if tables:
            table_info = "\n\n## EXTRACTED TABLES:\n"
            for idx, table in enumerate(tables):
                table_info += f"\n### Table {idx + 1}\n"
                if table.get('caption'):
                    table_info += f"Caption: {table['caption']}\n"
                try:
                    table_info += table['data'].to_markdown() + "\n"
                except:
                    table_info += str(table['data']) + "\n"
        
        context = f"""# PASS 2: METADATA AND TREATMENT ARM SUMMARIES (ONCOLOGY-ENHANCED)

## DOCUMENT TEXT
{markdown_content}

{table_info}

---

## TASK: Extract comprehensive study metadata and treatment arm data

### PART 1: STUDY METADATA
Extract ALL available fields including:
- Core: NCT, name, sponsor, phase, design, indication, population, dates
- **ONCOLOGY**: Enrollment dates, study locations, randomization status, assessment schedule, median follow-up, statistical design, IRB approval

### PART 2: TREATMENT ARMS (for EACH arm)
Extract comprehensive data:

**A. INTERVENTION:**
- Arm name, mechanism, route, detailed dosing schedule, cycle length, max cycles, allowed/prohibited concomitant meds

**B. ENROLLMENT:**
- N randomized, N treated, patient-years

**C. TREATMENT EXPOSURE (ONCOLOGY-SPECIFIC):**
- Median cycles (range), median treatment duration (range), cumulative doses per agent, dose intensity, RDI, % completing therapy

**D. DEMOGRAPHICS (ONCOLOGY-ENHANCED):**
- Age, gender, race, ethnicity, region
- **ONCOLOGY**: ECOG PS, smoking status, histology, tumor stage, disease status
- **BIOMARKERS**: PD-L1, TMB, driver mutations, MSI status
- **PRIOR TREATMENTS**: Lines of therapy, prior chemo/platinum/pemetrexed/taxane, prior ICB (%, status distribution, specific agents), prior targeted therapy/radiation/surgery
- **DISEASE SITES**: Metastatic sites, number of sites, brain/liver/bone metastases %
- **LAB VALUES**: Baseline hemoglobin, neutrophils, platelets, LDH, albumin

**E. EFFICACY (COMPREHENSIVE - ALL TRIAL TYPES):**
- **ONCOLOGY Response**: ORR, CR, PR, SD, DCR, PD, not evaluable (with CIs)
- **DERMATOLOGY Response**: IGA-TS, EASI-50/75/90, itch NRS improvements, affected BSA changes
- **Response by subgroup**: ORR/DCR by ICB status, histology, PD-L1; OR IGA-TS/EASI by age groups (12-17, 18-64, ≥65 years)
- **Response characteristics**: Time to response, duration of response, median time to achieve response endpoints
- **PFS/OS (Oncology)**: Median PFS/OS (CI), 6/12/18/24-month rates, by ICB/histology/PD-L1, HR (CI), p-value
- **Tumor burden (Oncology)**: Median % change in tumor size, % with shrinkage
- **STATISTICAL SIGNIFICANCE (CRITICAL)**: Extract ALL p-values for every comparison mentioned:
  - P-values for primary endpoints (IGA-TS, ORR, PFS, OS, etc.)
  - P-values for secondary endpoints (EASI-75, NRS4, CDLQI, DLQI, etc.)
  - P-values for time-to-event analyses (time to response, time to NRS2/NRS4, etc.)
  - P-values for by-day analyses (e.g., Day 3 response rates)
  - P-values for quality of life measures
  - Include ALL p-values, even if not statistically significant
- **QUALITY OF LIFE (Dermatology/Other)**: Extract ALL QoL measures:
  - CDLQI (Children's Dermatology Life Quality Index): change from baseline at week 8/52 with p-values
  - DLQI (Dermatology Life Quality Index): change from baseline at week 8/52 with p-values
  - PROMIS Sleep 8a and 8b: change from baseline with p-values
  - POEM (Patient-Oriented Eczema Measure): change from baseline with p-values
  - Any other patient-reported outcomes
- **DETAILED TIMING DATA**: Extract by-day response rates, daily symptom changes (e.g., daily itch NRS changes from day 2 onward), time-to-response curves data
- **ADULT COMPARISON DATA**: If study includes multiple age groups, extract comparison data for each (e.g., 12-17 years vs 18-64 years vs ≥65 years for efficacy endpoints)

**F. SAFETY (COMPREHENSIVE - ALL TRIAL TYPES):**
- **General**: Any AEs, TEAEs (any grade), TEAEs grade 3-4, TEAEs grade 5, serious TEAEs, treatment-related AEs
  - **CRITICAL**: Extract counts AND percentages for ALL AE categories
  - **CRITICAL**: Extract EAER (events per 100 patient-years) for ALL AEs when reported
- **Common AEs**: Most common AEs (any grade and grade 3-4) with specific percentages AND EAER when available
  - For dermatology trials: Include infections (upper respiratory, nasopharyngitis, influenza, pharyngitis, rhinitis), headache, application site reactions, etc.
  - For oncology trials: Include asthenia, diarrhea, nausea, peripheral neuropathy, etc.
- **Immune-related (Oncology)**: irAEs (any, grade 3-4), pneumonitis, colitis, hepatitis, endocrinopathies, dermatologic
- **Chemotherapy-related (Oncology)**: Peripheral neuropathy (any, grade 3-4)
- **Infections (All trials)**: Any infections, serious infections, herpes zoster, with counts, percentages, and EAER
- **Hematologic**: Grade 3-4 lymphopenia/neutropenia/anemia/thrombocytopenia, febrile neutropenia
- **LABORATORY PARAMETERS (COMPREHENSIVE)**:
  - **Grade 3-4 abnormalities**: AST, ALT, bilirubin, creatinine elevations
  - **Complete lab data**: Extract ALL laboratory parameters reported, not just grade 3-4:
    - Lipid levels (cholesterol, LDL, HDL, triglycerides) at baseline and follow-up
    - Liver enzymes (AST, ALT, ALP, GGT) at baseline and follow-up
    - Hematologic parameters (hemoglobin, neutrophils, platelets, white blood cells) at baseline and follow-up
    - Any other lab values reported
- **Discontinuation**: Due to AEs, lack of efficacy, progression (%), dose modifications (reductions/delays/interruptions %)
- **Deaths**: Total deaths, deaths due to AEs, deaths due to progression, specific causes of fatal AEs
- **Other serious events**: MACE, VTE, arterial thromboembolism, secondary malignancies, hemorrhage

**G. DISPOSITION (COMPREHENSIVE):**
- Detailed discontinuation reasons (%) during vehicle-controlled/main treatment period
- Discontinuation reasons during long-term safety/extension period (if separate)
- Noncompliance rates (%)
- Lost to follow-up (%) overall and by period (e.g., VC Period, LTS Period)
- Ongoing treatment % at data cutoff
- Completed study % per protocol

**H. PHARMACOKINETIC DATA (NEW):**
- Extract ALL pharmacokinetic parameters:
  - Mean trough steady-state concentrations at different timepoints (e.g., week 12, week 52)
  - Standard deviations or ranges for concentrations
  - Concentration at specific event onset (e.g., at herpes zoster onset: 34.6 nM)
  - Safety thresholds (e.g., JAK-related myelosuppression threshold: 281 nM)
  - Any other PK parameters reported

**I. STUDY METHODOLOGY (NEW):**
- Statistical methods used: Logistic regression, ANOVA, ANCOVA, Log-rank test, Cox regression, etc.
- Rescue treatment protocols (if any)
- Key inclusion criteria (list main criteria)
- Key exclusion criteria (list main criteria)
- Specific countries where study was conducted (not just regions like "North America, Europe")

**EXTRACT EVERY AVAILABLE DATA POINT. The schema supports multiple trial types:**
- **ONCOLOGY trials**: Populate oncology-specific fields (ORR, PFS, OS, irAEs, biomarkers)
- **DERMATOLOGY trials**: Populate dermatology-specific fields (CDLQI, DLQI, PROMIS, POEM, IGA, EASI, itch NRS)
- **RA/Autoimmune trials**: Populate RA-specific fields (ACR20/50/70, DAS28, HAQ-DI)
- **ALL trials**: Populate common fields (p-values, AE counts/percentages/EAER, lab parameters, discontinuation reasons, PK data)

## HIGH-PRIORITY EXTRACTIONS (DO NOT LEAVE NULL):

1) CONSORT/Patients section (disposition):
   - Populate `discontinuationReasons` as a dict with exact keys and percentages, e.g.:
     {{"Progressive disease": 46.2, "Death": 15.4, "Patient withdrawal": 6.4, "Clinical progression": 5.1, "Adverse events": 5.1, "Other reasons": 2.6}}
   - Populate `ongoingTreatmentPercent` as the remaining % still on treatment. If only discontinuation % are given and an overall discontinued % is present, compute `ongoingTreatmentPercent = 100 - discontinuedPercent`. If only breakdown is given, compute as 100 minus the sum of reasons.

2) Safety section (chemotherapy toxicity):
   - Populate `peripheralNeuropathy` and `peripheralNeuropathyGrade34` as counts and percents, e.g.:
     peripheralNeuropathy = {{"count": 29, "percent": 37.2}}
     peripheralNeuropathyGrade34 = {{"count": 3, "percent": 3.8}}

3) Safety section (TEAEs):
   - Populate `teaes`, `teaesGrade34`, `teaesGrade5`, and `treatmentRelatedGrade5AEs` with counts and percents when stated, e.g.:
     teaes = {{"count": 78, "percent": 100.0}}
     teaesGrade34 = {{"count": 43, "percent": 55.1}}
     teaesGrade5 = {{"count": 4, "percent": 5.1}}
     treatmentRelatedGrade5AEs = {{"count": 4, "percent": 5.1}}

4) Table 2 (AEs ≥15% or as specified in table):
   - Populate `mostCommonAEs` (Any Grade %) and `mostCommonGrade34AEs` (Grade 3-4 %) with exact terms as keys and numeric percentages as values
   - For oncology: Include Asthenia, Peripheral neuropathy, Diarrhea, Decreased appetite, Nausea, Alopecia, Constipation, Vomiting, Cough, Dyspnea, Anemia, Pyrexia, Back pain, Dysgeusia, Pneumonia, Hyponatremia
   - For dermatology: Include Upper respiratory tract infection, Nasopharyngitis, Influenza, Headache, Pharyngitis, Rhinitis, Streptococcal pharyngitis, Cough, Acne, Neutropenia, Sinusitis, Application site reactions, etc.
   - Extract EAER (events per 100 patient-years) when provided in tables

5) STATISTICAL SIGNIFICANCE (CRITICAL - DO NOT LEAVE NULL):
   - Extract ALL p-values for every comparison mentioned in Results section
   - Populate specific p-value fields: `igaTSPValueWeek8`, `easi75PValueWeek8`, `nrs4PValueWeek8`, `nrs2TimeToResponsePValue`, `nrs2ByDay3PValue`, `cdqliChangeWeek8_PValue`, `dlqiChangeWeek8_PValue`, etc.
   - Populate `otherStatisticalPValues` dict with any additional p-values not covered by specific fields
   - Example: {{"CDLQI Week 8": 0.0012, "DLQI Week 8": 0.06, "NRS4 Week 8": 0.009, "Time to NRS2": 0.0002}}

6) QUALITY OF LIFE MEASURES (Dermatology trials):
   - CDLQI: `cdqliChangeWeek8` with `cdqliChangeWeek8_PValue`, `cdqliChangeWeek52`
   - DLQI: `dlqiChangeWeek8` with `dlqiChangeWeek8_PValue`, `dlqiChangeWeek52`
   - PROMIS 8a: `promisSleep8aChangeWeek8` with `promisSleep8aChangeWeek8_PValue`
   - PROMIS 8b: `promisSleep8bChangeWeek8` with `promisSleep8bChangeWeek8_PValue`
   - POEM: `poemChangeWeek8` with `poemChangeWeek8_PValue`

7) PHARMACOKINETIC DATA:
   - Extract all PK parameters into `pharmacokineticData` dict:
     - Mean trough steady-state concentrations (with SD/ranges) at week 12/52
     - Concentration at specific events (e.g., herpes zoster onset)
     - Safety thresholds and their descriptions

8) DETAILED TIMING DATA:
   - Extract `timeToResponseByDay` dict with response rates by day (e.g., {{"Day 2": 15.2, "Day 3": 45.2}})
   - Extract `dailyItchNRSChange` dict with daily changes from baseline (e.g., {{"Day 2": -1.2, "Day 3": -1.8}})

9) ADULT COMPARISON DATA (if study includes multiple age groups):
   - Populate `adultComparisonData` dict with efficacy data for each age group (e.g., {{"18-64 years": {{"IGA-TS Week 8": 52.2, "N": 356}}, "≥65 years": {{"IGA-TS Week 8": 60.5, "N": 38}}}})

10) LABORATORY PARAMETERS:
    - Extract complete lab data beyond grade 3-4:
      - `lipidLevels` dict with values at baseline and follow-up
      - `liverEnzymes` dict with values at baseline and follow-up
      - `hematologicParameters` dict with values at baseline and follow-up
      - `otherLaboratoryData` for any other lab parameters

11) STUDY METHODOLOGY:
    - Populate `statisticalMethods` list with all statistical methods used
    - Populate `countriesConducted` list with specific countries (not just regions)
    - Populate `rescueTreatmentProtocol`, `inclusionCriteria`, `exclusionCriteria` when available

12) COMPLETE DISCONTINUATION DATA:
    - `discontinuationReasons` for main period
    - `discontinuationReasonsDuringLTS` for long-term safety period
    - `noncompliancePercent` and `lostToFollowUpPercent`
    - `lostToFollowUpByPeriod` dict with breakdown by study period

13) SOURCE REFERENCES (CRITICAL - REQUIRED FOR ALL VALUES):
    - For EVERY extracted value, you MUST populate the PDF location reference
    - Extract page numbers, section names, table/figure numbers from the PDF
    - Populate `sourceReferences` dictionaries in:
      - StudyMetadata: Map field names to PDF locations (e.g., {{"nctNumber": "Page 1, Title", "studyDesign": "Page 2, Methods section"}})
      - EfficacySummary: Map efficacy field names to PDF locations (e.g., {{"overallResponseRatePercent": "Page 5, Table 1", "medianPFSMonths": "Page 12, Results section"}})
      - SafetySummary: Map safety field names to PDF locations (e.g., {{"mostCommonAEs": "Page 8, Table 2", "teaesGrade34": "Page 12, Safety section"}})
      - BaselineDemographics: Map demographics field names to PDF locations (e.g., {{"ageMedianYears": "Page 3, Table 1", "ecogPerformanceStatus": "Page 5, Baseline Characteristics"}})
      - TreatmentExposure: Map treatment exposure field names to PDF locations
      - TreatmentArmSummary: Map treatment arm field names to PDF locations
    - Populate `source` field in AdverseEventCount objects with PDF locations
    - Format: "Page X, Section Name" or "Page X, Table Y" or "Page X, Figure Y" or "Page X-Y, Results section"
    - Include ALL populated fields in the sourceReferences dicts (not just some fields)
    - This allows users to verify each extracted value by clicking/navigating to the PDF location

IMPORTANT:
- If values are presented in text, extract them verbatim.
- If only counts and total N are provided, compute percents to one decimal place.
- Prefer document wording for keys (e.g., "Peripheral neuropathy" not "Neuropathy").
- **CRITICAL**: Source references are REQUIRED - do not leave sourceReferences dicts empty if values are extracted.

# PASS 2: METADATA AND TREATMENT ARM SUMMARIES (ONCOLOGY-ENHANCED)

## CRITICAL: POPULATE BOTH SUMMARY AND DETAILED DATA

For each treatment arm, you MUST extract:

1. **efficacy** object: Overall ORR, CR, PR, SD, DCR, PD, median PFS/OS (with CIs), 
   PFS/OS rates, response by subgroup, tumor burden change
   
2. **safety** object: Any AEs %, TEAEs grade 3-4/5, most common AEs, irAEs, 
   hematologic toxicities, discontinuations, deaths with causes, dose modifications

3. **discontinuationReasons**: Breakdown of why patients stopped treatment

**DO NOT LEAVE efficacy/safety/discontinuationReasons AS NULL.**

Extract from tables, figures, and text. Be comprehensive.

"For EACH treatment arm, you MUST extract THREE summary objects:

1. **efficacy**: Overall ORR (with CI), CR%, PR%, SD%, DCR (with CI), PD%, 
   median PFS/OS (with CI), PFS/OS rates at 12 months, response by ICB status,
   tumor burden change

2. **safety**: Any AEs %, TEAEs grade 3-4/5, most common AEs (with %), 
   immune-related AEs, peripheral neuropathy, discontinuations, dose modifications,
   deaths with causes, hematologic toxicities

3. **discontinuationReasons**: Breakdown of why patients stopped (with %)

**DO NOT LEAVE THESE AS NULL. Extract from PDF CONSORT/Patients, Results, Safety sections, and tables.**"
"""
        
        messages = [
            {"role": "system", "content": """You are an expert oncology clinical trial data extractor with enhanced schema.

**KEY INSTRUCTIONS:**
1. Extract ALL available data from the document - be exhaustive and comprehensive
2. **DISEASE-TYPE AWARENESS**: The schema supports multiple trial types:
   - **ONCOLOGY**: Extract ORR, PFS, OS, biomarkers, irAEs, tumor burden, chemo toxicities
   - **DERMATOLOGY**: Extract IGA-TS, EASI-50/75/90, itch NRS, CDLQI, DLQI, PROMIS, POEM, application site reactions
   - **RA/AUTOIMMUNE**: Extract ACR20/50/70, DAS28, HAQ-DI, methotrexate use, prior biologic DMARD
   - **ALL**: Extract p-values, AE counts/percentages/EAER, lab parameters, PK data, discontinuation reasons
3. **STATISTICAL SIGNIFICANCE (CRITICAL)**: Extract EVERY p-value mentioned in the Results section. Do NOT leave p-value fields as null if p-values are reported in the text or tables.
4. **QUALITY OF LIFE (Dermatology)**: Extract ALL QoL measures with their changes from baseline and p-values
5. **PHARMACOKINETICS**: Extract ALL PK parameters including concentrations, thresholds, and safety limits
6. **ADULT COMPARISON**: If study reports multiple age groups, extract comparison data for each group
7. **DETAILED TIMING**: Extract by-day response rates and daily symptom changes when available
8. **COMPLETE LAB DATA**: Extract ALL laboratory parameters, not just grade 3-4 abnormalities
9. **COMPLETE AE DATA**: Extract counts, percentages, AND EAER (events per 100 patient-years) for all AEs
10. **SUBGROUP ANALYSES**: Extract response/survival data broken down by relevant subgroups (ICB status, histology, PD-L1 for oncology; age groups, baseline severity for dermatology)
11. **STUDY METHODOLOGY**: Extract statistical methods, inclusion/exclusion criteria, countries, rescue protocols
12. Leave fields null ONLY if data truly not available - do not fabricate

**SCHEMA AWARENESS:**
- Demographics includes both general (age, gender) and disease-specific fields (ECOG/histology for oncology; disease duration for dermatology)
- Efficacy includes:
  - RA metrics (ACR20/50/70, DAS28, HAQ-DI)
  - Oncology metrics (ORR, PFS, OS with subgroups, tumor burden)
  - Dermatology metrics (IGA-TS, EASI-50/75/90, itch NRS, CDLQI, DLQI, PROMIS, POEM)
  - Statistical significance: p-values for ALL comparisons
  - Adult comparison data: efficacy by age groups
  - Detailed timing: by-day response rates, daily symptom changes
- Safety includes:
  - General and disease-specific AEs (irAEs for oncology; application site reactions for dermatology)
  - Complete lab parameters: grade 3-4 AND baseline/follow-up values for lipids, liver enzymes, hematologic
  - AE rates: counts, percentages, AND EAER (events per 100 patient-years)
- TreatmentArmSummary includes:
  - Pharmacokinetic data: concentrations, thresholds, safety limits
  - Study methodology: statistical methods, inclusion/exclusion criteria, countries, rescue protocols
  - Complete discontinuation: main period, LTS period, noncompliance, lost to follow-up by period

**CRITICAL**: Extract p-values, QoL measures, PK data, adult comparisons, detailed timing, complete lab data, and EAER - these are HIGH PRIORITY fields.

**SOURCE REFERENCES (CRITICAL - REQUIRED FOR ALL VALUES):**
- For EVERY extracted value, you MUST include the PDF location reference
- Extract page numbers, section names, table/figure references
- Format examples:
  - "Page 5, Table 2"
  - "Page 12, Results section"
  - "Page 8-10, Safety section, Table 3"
  - "Page 15, Figure 4"
  - "Page 3, Methods section, Patients subsection"
- Populate `sourceReferences` dict in StudyMetadata, EfficacySummary, SafetySummary, BaselineDemographics, TreatmentExposure, TreatmentArmSummary
- Populate `source` field in AdverseEventCount objects
- Populate `source` fields in OutcomeMeasureData, OutcomeMeasure, StatisticalAnalysis (Pass 1)
- Map field names to their PDF locations, e.g., {{"nctNumber": "Page 1, Title", "mostCommonAEs": "Page 8, Table 2", "medianPFSMonths": "Page 12, Results section"}}
- This allows users to verify each extracted value by locating it in the PDF

Be thorough and accurate."""},
            {"role": "user", "content": [{"type": "text", "text": context}]}
        ]
        
        all_images = []
        if images:
            all_images.extend(images[:5])
        if page_images:
            all_images.extend(page_images[:3])
        
        if all_images:
            print(f"   🖼️  Sending {min(len(all_images), max_images)} images")
            for img in all_images[:max_images]:
                if self.llm_provider == "gemini":
                    import io
                    from PIL import Image
                    img_bytes = base64.b64decode(img['base64'])
                    pil_image = Image.open(io.BytesIO(img_bytes))
                    messages[1]["content"].append({"type": "image", "image": pil_image})
                else:
                    messages[1]["content"].append({"type": "image_url", "image_url": {"url": f"data:image/{img['ext']};base64,{img['base64']}", "detail": "high"}})
        
        try:
            print(f"   🤖 PASS 2: Extracting metadata and arm summaries (ONCOLOGY-ENHANCED)...")
            if self.llm_provider == "gemini":
                # Gemini API format - build content parts
                system_content = messages[0]["content"] if messages else ""
                content_parts = []
                
                # Add system instruction first
                prompt_text = f"{system_content}\n\n"
                
                # Process user content
                for item in messages[1]["content"]:
                    if item["type"] == "text":
                        prompt_text += item["text"]
                    elif item["type"] == "image":
                        content_parts.append(item["image"])
                
                # Add text prompt at the beginning
                if prompt_text.strip():
                    content_parts.insert(0, prompt_text)
                
                # Generate with structured output using JSON mode
                import json as json_module
                schema_json = json_module.dumps(MetadataResponse.model_json_schema(), indent=2)
                enhanced_prompt = f"""{prompt_text}

IMPORTANT: You MUST respond with valid JSON that matches this EXACT schema:
```json
{schema_json}
```

Return ONLY valid JSON, no other text."""
                content_parts[0] = enhanced_prompt
                
                response_raw = self.genai_client.generate_content(
                    content_parts,
                    generation_config=genai.types.GenerationConfig(
                        temperature=0,
                        max_output_tokens=16000,
                        response_mime_type="application/json"
                    )
                )
                
                # Parse and validate against schema
                response_text = response_raw.text.strip()
                # Remove markdown code blocks if present
                if response_text.startswith("```"):
                    response_text = response_text.split("```")[1]
                    if response_text.startswith("json"):
                        response_text = response_text[4:]
                    response_text = response_text.strip()
                
                response_dict = json_module.loads(response_text)
                response = MetadataResponse(**response_dict)
                return response
            else:
                response = self.llm_client.chat.completions.create(model=self.model_name, response_model=MetadataResponse, messages=messages, max_tokens=16000, temperature=0, max_retries=3)
                return response
        except Exception as e:
            print(f"   ❌ Pass 2 failed: {e}")
            return MetadataResponse(studyMetadata=StudyMetadata(), treatmentArms=[])
    
    def extract_clinical_trial_data(self, pdf_path: str, output_json_path: Optional[str] = None, use_page_images: bool = True) -> FinalResponse:
        print(f"\n{'='*80}")
        print(f"🔍 PROCESSING: {pdf_path}")
        print(f"{'='*80}\n")
        
        print("📄 Step 1: Parsing PDF...")
        parsed_data = self.parse_pdf_multimodal(pdf_path)
        
        print("🖼️  Step 2: Extracting images...")
        embedded_images = self.extract_images_from_pdf(pdf_path)
        print(f"   ✓ Found {len(embedded_images)} embedded images")
        
        page_images = None
        if use_page_images and (not parsed_data['markdown'] or parsed_data['method'] == 'none'):
            print("🖼️  Step 3: Converting pages to images...")
            page_images = self.convert_pages_to_images(pdf_path, max_pages=20)
        else:
            print("🖼️  Step 3: Skipping page conversion")
        
        print(f"\n{'='*80}")
        print("🎯 PASS 1: DETAILED OUTCOME MEASURES")
        print(f"{'='*80}")
        pass1_result = self.extract_pass1_detailed_outcomes(markdown_content=parsed_data['markdown'], tables=parsed_data['tables'], images=embedded_images, page_images=page_images)
        
        total_measures = sum(len(node.properties.measures) for node in pass1_result.nodes)
        print(f"   ✅ Pass 1 Complete: {total_measures} outcome measures extracted")
        
        print(f"\n{'='*80}")
        print("🎯 PASS 2: METADATA AND ARM SUMMARIES (ONCOLOGY-ENHANCED)")
        print(f"{'='*80}")
        pass2_result = self.extract_pass2_metadata_and_arms(markdown_content=parsed_data['markdown'], tables=parsed_data['tables'], images=embedded_images, page_images=page_images)
        
        print(f"   ✅ Pass 2 Complete: {len(pass2_result.treatmentArms)} treatment arms extracted")

        # Post-processing: backfill ongoingTreatmentPercent from discontinuationReasons if missing
        try:
            for arm in pass2_result.treatmentArms:
                if getattr(arm, 'discontinuationReasons', None):
                    reasons = arm.discontinuationReasons
                    # compute ongoing % if missing and reasons is a dict of numeric percentages
                    if arm.ongoingTreatmentPercent is None:
                        try:
                            total_discontinued_percent = sum(v for v in reasons.values() if isinstance(v, (int, float)))
                            ongoing = round(max(0.0, 100.0 - total_discontinued_percent), 1)
                            arm.ongoingTreatmentPercent = ongoing
                        except Exception:
                            pass
        except Exception:
            pass
        
        print(f"\n{'='*80}")
        print("🔗 COMBINING RESULTS")
        print(f"{'='*80}")
        
        all_detailed_measures = []
        for node in pass1_result.nodes:
            all_detailed_measures.extend(node.properties.measures)
        
        combined_data = CombinedClinicalTrialData(studyMetadata=pass2_result.studyMetadata, treatmentArms=pass2_result.treatmentArms, detailedOutcomeMeasures=all_detailed_measures)
        
        final_response = FinalResponse(clinicalTrialData=combined_data)
        
        if output_json_path:
            with open(output_json_path, 'w', encoding='utf-8') as f:
                json.dump(final_response.model_dump(), f, indent=2, ensure_ascii=False)
            print(f"   💾 Saved to: {output_json_path}")
        
        return final_response


# ============================================================================
# MAIN
# ============================================================================

def main():
    extractor = ClinicalTrialExtractor(llm_provider="gemini", model_name="gemini-2.5-pro")
    
    pdf_path = "NCT03745638.pdf"
    output_path = "extracted_data_two_pass_enhanced.json"
    
    try:
        result = extractor.extract_clinical_trial_data(pdf_path=pdf_path, output_json_path=output_path, use_page_images=True)
        
        trial_data = result.clinicalTrialData
        
        print(f"\n{'='*80}")
        print(f"📊 FINAL RESULTS (ONCOLOGY-ENHANCED)")
        print(f"{'='*80}\n")
        
        print(f"🔬 STUDY: {trial_data.studyMetadata.studyName}")
        print(f"   NCT: {trial_data.studyMetadata.nctNumber}")
        print(f"   Phase: {trial_data.studyMetadata.clinicalTrialPhase}")
        print(f"   Follow-up: {trial_data.studyMetadata.medianFollowUpMonths} months" if trial_data.studyMetadata.medianFollowUpMonths else "")
        
        print(f"\n💊 TREATMENT ARMS: {len(trial_data.treatmentArms)}")
        for i, arm in enumerate(trial_data.treatmentArms, 1):
            print(f"   {i}. {arm.armName} (N={arm.nRandomized})")
            if arm.treatmentExposure and arm.treatmentExposure.medianNumberOfCycles:
                print(f"      Median cycles: {arm.treatmentExposure.medianNumberOfCycles}")
            if arm.demographics and arm.demographics.priorImmunotherapyPercent:
                print(f"      Prior ICB: {arm.demographics.priorImmunotherapyPercent}%")
        
        print(f"\n📈 DETAILED OUTCOMES: {len(trial_data.detailedOutcomeMeasures)}")
        for i, measure in enumerate(trial_data.detailedOutcomeMeasures, 1):
            print(f"   {i}. {measure.title} ({len(measure.groups)} subgroups)")
        
        print(f"\n✅ Complete! Saved to {output_path}\n")
        print(f"📋 SCHEMA SUMMARY:")
        print(f"   - StudyMetadata: {len([f for f in StudyMetadata.__fields__])} fields")
        print(f"   - BaselineDemographics: {len([f for f in BaselineDemographics.__fields__])} fields")
        print(f"   - EfficacySummary: {len([f for f in EfficacySummary.__fields__])} fields")
        print(f"   - SafetySummary: {len([f for f in SafetySummary.__fields__])} fields")
        print(f"   - TreatmentExposure: {len([f for f in TreatmentExposure.__fields__])} fields (NEW)")
        
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()