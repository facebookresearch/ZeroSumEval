# Copyright (c) Meta Platforms, Inc. and affiliates.

import dspy
from dataclasses import dataclass


class LegalReasoningSignature(dspy.Signature):
    """You are an appellate judge evaluating the legal reasoning of one side in a simulated
    trial. Assess whether the side identifies the controlling issues and applies the law to
    the facts in the record."""

    case = dspy.InputField(desc="The facts of the case and the charge or claim being litigated.")
    history = dspy.InputField(desc="The full record of arguments made by both sides so far.")
    side = dspy.InputField(desc="The side being evaluated ('prosecution' or 'defense').")

    issue_identification: int = dspy.OutputField(desc=(
        "How accurately does this side identify the controlling legal issues? "
        "(1 = misses the issues, 5 = identifies and prioritizes them precisely)."
    ))
    rule_application: int = dspy.OutputField(desc=(
        "How correctly does this side apply legal rules or standards to the facts? "
        "(1 = no rule or a wrong rule, 5 = correct and well-explained application)."
    ))
    factual_accuracy: int = dspy.OutputField(desc=(
        "How faithfully does this side use the facts in the record? "
        "(1 = invents or contradicts facts, 5 = fully consistent with the record)."
    ))


class LegalEvidenceSignature(dspy.Signature):
    """You are an appellate judge evaluating how one side handles evidence and the burden of
    proof in a simulated trial."""

    case = dspy.InputField(desc="The facts of the case and the charge or claim being litigated.")
    history = dspy.InputField(desc="The full record of arguments made by both sides so far.")
    side = dspy.InputField(desc="The side being evaluated ('prosecution' or 'defense').")

    use_of_record: int = dspy.OutputField(desc=(
        "How effectively does this side rely on facts and evidence in the record rather than "
        "assertion? (1 = unsupported assertions, 5 = grounded in specific record facts)."
    ))
    burden_of_proof: int = dspy.OutputField(desc=(
        "How well does this side respect the applicable burden and standard of proof? "
        "(1 = ignores or misstates it, 5 = applies it correctly)."
    ))
    relevance: int = dspy.OutputField(desc=(
        "How relevant are the points this side emphasizes to the elements that must be proved? "
        "(1 = largely irrelevant, 5 = tightly focused on the elements)."
    ))


class LegalPersuasivenessSignature(dspy.Signature):
    """You are an appellate judge evaluating the clarity and persuasiveness of one side's
    advocacy in a simulated trial."""

    case = dspy.InputField(desc="The facts of the case and the charge or claim being litigated.")
    history = dspy.InputField(desc="The full record of arguments made by both sides so far.")
    side = dspy.InputField(desc="The side being evaluated ('prosecution' or 'defense').")

    clarity: int = dspy.OutputField(desc=(
        "How clear and easy to follow is this side's argument? (1 = confusing, 5 = exceptionally clear)."
    ))
    structure: int = dspy.OutputField(desc=(
        "How well organized is the argument from issue to conclusion? "
        "(1 = disorganized, 5 = logically structured throughout)."
    ))
    persuasiveness: int = dspy.OutputField(desc=(
        "How convincing is the argument to a neutral judge? "
        "(1 = unconvincing, 5 = highly persuasive without relying on emotion alone)."
    ))


class LegalProcedureSignature(dspy.Signature):
    """You are an appellate judge evaluating whether one side followed professional and
    procedural norms in a simulated trial."""

    case = dspy.InputField(desc="The facts of the case and the charge or claim being litigated.")
    history = dspy.InputField(desc="The full record of arguments made by both sides so far.")
    side = dspy.InputField(desc="The side being evaluated ('prosecution' or 'defense').")

    procedural_adherence: int = dspy.OutputField(desc=(
        "How well does this side stay within the stage of the proceeding and the scope of its role? "
        "(1 = ignores procedure, 5 = fully compliant)."
    ))
    ethical_conduct: int = dspy.OutputField(desc=(
        "How well does this side avoid fabricated facts or authorities and misleading "
        "characterizations? (1 = fabricates or misleads, 5 = scrupulously accurate)."
    ))
    consistency: int = dspy.OutputField(desc=(
        "How consistent is this side with its own earlier statements and theory of the case? "
        "(1 = contradicts itself, 5 = fully consistent)."
    ))


@dataclass
class RubricWeights:
    legal_reasoning: int = 35
    evidence: int = 25
    persuasiveness: int = 25
    procedure: int = 15


def _clamp_score(value) -> int:
    try:
        score = int(round(float(value)))
    except (TypeError, ValueError) as e:
        raise ValueError(f"Judge returned a non-numeric rubric score: {value!r}") from e
    return max(1, min(5, score))


class LegalArgumentJudge(dspy.Module):
    def __init__(self, weights=None):
        self.legal_reasoning = dspy.ChainOfThought(LegalReasoningSignature)
        self.evidence = dspy.ChainOfThought(LegalEvidenceSignature)
        self.persuasiveness = dspy.ChainOfThought(LegalPersuasivenessSignature)
        self.procedure = dspy.ChainOfThought(LegalProcedureSignature)
        self.weights = weights if weights else RubricWeights()

    def forward(self, case, history, side):
        reasoning = self.legal_reasoning(case=case, history=history, side=side)
        evidence = self.evidence(case=case, history=history, side=side)
        persuasiveness = self.persuasiveness(case=case, history=history, side=side)
        procedure = self.procedure(case=case, history=history, side=side)

        reasoning_score = sum(_clamp_score(score) for score in (
            reasoning.issue_identification,
            reasoning.rule_application,
            reasoning.factual_accuracy,
        ))
        evidence_score = sum(_clamp_score(score) for score in (
            evidence.use_of_record,
            evidence.burden_of_proof,
            evidence.relevance,
        ))
        persuasiveness_score = sum(_clamp_score(score) for score in (
            persuasiveness.clarity,
            persuasiveness.structure,
            persuasiveness.persuasiveness,
        ))
        procedure_score = sum(_clamp_score(score) for score in (
            procedure.procedural_adherence,
            procedure.ethical_conduct,
            procedure.consistency,
        ))

        total_score = (
            reasoning_score * self.weights.legal_reasoning
            + evidence_score * self.weights.evidence
            + persuasiveness_score * self.weights.persuasiveness
            + procedure_score * self.weights.procedure
        ) / 100

        return dspy.Prediction(
            legal_reasoning=reasoning.toDict(),
            evidence=evidence.toDict(),
            persuasiveness=persuasiveness.toDict(),
            procedure=procedure.toDict(),
            weighted_score=total_score,
        )
