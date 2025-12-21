# 2nd Quantum AI Online Challenge Overview

## 1. Overview
The 2nd Quantum AI Online Challenge is a hands-on hackathon where participants design quantum machine learning (QML) models, submit their quantum circuits as JSON, and see their performance evaluated on a hidden test set using a GPU-based grading system.

## 2. Theme
**“From Quantum Circuits to Real-World Inference”**
Design, implement, and evaluate a quantum model that performs classification on a given dataset, under fixed resource constraints.

## 3. Organizers & Sponsors
**Hosts / Organizers**: NORMA, AIFactory
**Sponsors**: School of Quantum at Korea University, Rigetti Computing, KT cloud, KOLON BENIT
**Partner / Cooperation**: QISCA, QUDORA TECHNOLOGIES, QSL

## 4. Important Dates
- **Registration Period**: ~ January 23, 2026, 17:00
- **On-site Preliminary Kickoff**: December 17, 2025 (Korea University Hana Square)
- **Online 1st Challenge**: December 17, 2025, 17:00 ~ January 23, 2026, 17:00
- **On-site Final Round Kickoff**: February 3, 2026 (Sejong Convention Center)
- **Online 2nd Challenge**: February 3, 2026 ~ February 20, 2026
- **Award Ceremony**: February 27, 2026 (TBC)

## 5. Eligibility
- AI/ML developers, software engineers, data scientists, students.
- Team size: 1–5 members.

## 6. How to Participate
1. Register on the challenge page.
2. Form a team.
3. Complete pre-challenge tutorials.
4. Download starter kit.
5. Design and train model.
6. Submit JSON file.

## 7. Tutorials
- [Tutorial](https://aifactory.space/task/9247/overview)
- [Training Course](https://aifactory.space/page/norma/training)

## 8. Task, Data & Constraints
**Task**: Build a quantum model for classification.
**Data**:
- Training set: 16 data points (provided).
- Hidden test set: 2000 data points (organizer only).

**Constraints**:
- **Max Qubits**: 8
- **Max Depth**: None
- **Measurement**: 2 qubit probability measure
- **Time/Params**: None

## 9. Submission Format
JSON file containing:
```json
{
  "measurements": [m0, m1],   // integer indices
  "qasm": "OPENQASM 3.0; ..." // quantum circuit string
}
```

## 10. Submission Limit
5 submissions per day per team.

## 11. Grading Pipeline
- **Upload**: JSON via AIFactory.
- **Grading**: GPU/CPU server builds circuit from QASM, runs on hidden test set.
- **Metrics**: Accuracy, Phase diagrams, Confusion matrix.
- **Feedback**: Accuracy, plots, error summary.

## 12. Evaluation
- **Preliminary**: Accuracy on hidden test set. Ties broken by CNOT count, submission time.
- **Final**: Hardware constraints, real quantum device execution.

## 13. Prizes
- Grand Prize: $7,000
- Gold Prize: $3,500
- Silver Prize A/B: $2,000 each
- Bronze Prize A/B: $1,000 each
- Honorable Mention: $700

## 14. Code of Conduct
- Original work only.
- No sharing of hidden test data.
- Results may be used for research/education.

## 15. Contact
- AIFactory Q&A board.
- Email: contact@aifactory.page
