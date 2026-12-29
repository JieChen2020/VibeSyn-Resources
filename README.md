VibeSyn Resources
Tools, equipment control software, and benchmark datasets for the VibeSyn system.

Main Repository · LabVIEW Software · Benchmark Datasets
Overview
This repository serves as a companion repository to VibeSyn, providing computational tools, laboratory automation software, hardware communication interfaces, and benchmark datasets for AI-driven chemical synthesis.

These resources support retrosynthetic planning, reaction optimization, automated experimental execution, spectral analysis, and the evaluation of large language models (LLMs) in chemistry-related tasks.
Repository Structure
Directory	Description
BO	Bayesian optimization tools for experimental condition optimization.
HTTP_server	HTTP-based communication interfaces for automated reaction, extraction, and separation workflows.
LabVIEW	LabVIEW-based software for laboratory equipment control and experimental automation.
Opentrons	Liquid-handling protocols, custom labware definitions, and control interfaces for Opentrons robotic systems.
RetroDesign	Retrosynthetic planning interfaces and molecular information processing tools.
spectrum	Experimental NMR data processing, spectral prediction, and automated report generation.
benchmark	Benchmark datasets, evaluation scripts, and model responses for chemistry-related tasks.
1. Laboratory Automation
HTTP Communication Interfaces
The HTTP_server directory provides communication interfaces between the VibeSyn system and laboratory automation software.

The interfaces support the following experimental workflows:
- Reaction execution and optimization
- Liquid–liquid extraction execution and optimization
- Separation execution and optimization
LabVIEW Software
The LabVIEW software provides instrument control and experimental automation capabilities for the VibeSyn system.

The software is archived on Zenodo and can be accessed through the following link.

Download LabVIEW Software
Opentrons
The Opentrons directory contains robotic liquid-handling resources, including:
- Automated liquid addition protocols
- Shaker control scripts
- Custom labware definitions
- HTTP communication interfaces
2. Computational Tools
Retrosynthetic Planning
RetroDesign provides an HTTP interface for retrosynthetic route planning through the ChemLex API, together with utilities for molecular information processing.
Bayesian Optimization
BO provides Bayesian optimization algorithms and service interfaces for recommending subsequent experimental conditions based on previous experimental results.
NMR Spectral Analysis
spectrum provides tools for processing and analyzing experimental nuclear magnetic resonance (NMR) data, including:
- ¹H NMR analysis
- ¹³C NMR analysis
- NMR spectral prediction
- Automated report generation
3. Benchmark Datasets
The benchmark directory contains datasets, evaluation scripts, and model responses for assessing the performance of LLMs across five chemistry-related tasks.
Benchmark	Task description	Evaluation focus
BDE	Bond dissociation energy prediction	Chemical knowledge and numerical prediction
TLC	Thin-layer chromatography image interpretation	Visual recognition and Rf determination
Extraction	Liquid–liquid phase separation assessment	Visual recognition and experimental decision-making
JSON	Conversion of experimental procedures into structured JSON instructions	Instruction following and structured output generation
Peptide	Peptide cyclization outcome prediction	Chemical reasoning and synthesis prediction
The benchmark resources include:
- Task-specific questions and reference answers
- Experimental images for visual interpretation tasks
- System prompts and task-specific knowledge
- Model-generated responses and evaluation results
- Python scripts for automated benchmarking
Selected tasks include comparative evaluations with and without domain-specific knowledge or few-shot examples.
Getting Started
Clone this repository:
git clone https://github.com/JieChen2020/VibeSyn-Resources.git
cd VibeSyn-Resources

For deployment of the VibeSyn platform, please refer to the main VibeSyn repository.

Individual modules may require additional Python dependencies, external API credentials, instrument-specific configurations, or compatible laboratory hardware.
Related Resources
Resource	Link
VibeSyn platform	GitHub
VibeSyn companion resources	GitHub
LabVIEW control software	Zenodo
