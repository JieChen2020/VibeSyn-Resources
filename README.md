<img width="2560" height="1444" alt="image" src="https://github.com/user-attachments/assets/15c71acc-e5e5-4913-94e4-d8f441f68765" /># VibeSyn Resources

**Tools, equipment control software, and benchmark datasets for the VibeSyn system.**



## Overview

This repository serves as a companion repository to [VibeSyn](https://github.com/guikunchen/VibeSyn), providing computational tools, laboratory automation software, hardware communication interfaces, and benchmark datasets for AI-driven chemical synthesis.

These resources support retrosynthetic planning, reaction optimization, automated experimental execution, spectral analysis, and the evaluation of large language models (LLMs) in chemistry-related tasks.

## Repository Structure

| Directory                    | Description                                                  |
| ---------------------------- | ------------------------------------------------------------ |
| [BO](./BO)                   | Bayesian optimization tools for experimental condition optimization. |
| [HTTP_server](./HTTP_server) | HTTP-based communication interfaces for automated reaction, extraction, and separation workflows. |
| [LabVIEW](./LabVIEW)         | LabVIEW-based software for laboratory equipment control and experimental automation. |
| [Opentrons](./Opentrons)     | Liquid-handling protocols, custom labware definitions, and control interfaces for Opentrons robotic systems. |
| [RetroDesign](./RetroDesign) | Retrosynthetic planning interfaces and molecular information processing tools. |
| [spectrum](./spectrum)       | Experimental NMR data processing, spectral prediction, and automated report generation. |
| [benchmark](./benchmark)     | Benchmark datasets, evaluation scripts, and model responses for chemistry-related tasks. |

## 1. Laboratory Automation

### HTTP Communication Interfaces

The [HTTP_server](./HTTP_server) directory provides communication interfaces between the VibeSyn system and laboratory automation software.

The interfaces support the following experimental workflows:

- Reaction execution and optimization
- Liquid–liquid extraction execution and optimization
- Separation execution and optimization

### LabVIEW Software

The LabVIEW software provides instrument control and experimental automation capabilities for the VibeSyn system.

The software is archived on Zenodo and can be accessed through the following link.

**[Download LabVIEW Software](https://doi.org/10.5281/zenodo.23764485)**

### Opentrons

The [Opentrons](./Opentrons) directory contains robotic liquid-handling resources, including:

- Automated liquid addition protocols
- Shaker control scripts
- Custom labware definitions
- HTTP communication interfaces

## 2. Computational Tools

### Retrosynthetic Planning

[RetroDesign](./RetroDesign) provides an HTTP interface for retrosynthetic route planning through the ChemLex API, together with utilities for molecular information processing.

### Bayesian Optimization

[BO](./BO) provides Bayesian optimization algorithms and service interfaces for recommending subsequent experimental conditions based on previous experimental results.

### NMR Spectral Analysis

[spectrum](./spectrum) provides tools for processing and analyzing experimental nuclear magnetic resonance (NMR) data, including:

- ¹H NMR analysis
- ¹³C NMR analysis
- NMR spectral prediction
- Automated report generation

## 3. Benchmark Datasets

The [benchmark](./benchmark) directory contains datasets, evaluation scripts, and model responses for assessing the performance of LLMs across five chemistry-related tasks.

| Benchmark                            | Task description                                             | Evaluation focus                                       |
| ------------------------------------ | ------------------------------------------------------------ | ------------------------------------------------------ |
| [BDE](./benchmark/BDE)               | Bond dissociation energy prediction                          | Chemical knowledge and numerical prediction            |
| [TLC](./benchmark/TLC)               | Thin-layer chromatography image interpretation               | Visual recognition and Rf determination                |
| [Extraction](./benchmark/extraction) | Liquid–liquid phase separation assessment                    | Visual recognition and experimental decision-making    |
| [JSON](./benchmark/JSON)             | Conversion of experimental procedures into structured JSON instructions | Instruction following and structured output generation |
| [Peptide](./benchmark/peptide)       | Peptide cyclization outcome prediction                       | Chemical reasoning and synthesis prediction            |

The benchmark resources include:

- Task-specific questions and reference answers
- Experimental images for visual interpretation tasks
- System prompts and task-specific knowledge
- Model-generated responses and evaluation results
- Python scripts for automated benchmarking

Selected tasks include comparative evaluations with and without domain-specific knowledge or few-shot examples.

## Getting Started

Clone this repository:

```
git clone https://github.com/JieChen2020/VibeSyn-Resources.git
cd VibeSyn-Resources
```

For deployment of the VibeSyn platform, please refer to the [main VibeSyn repository](https://github.com/guikunchen/VibeSyn).

Individual modules may require additional Python dependencies, external API credentials, instrument-specific configurations, or compatible laboratory hardware.

## Related Resources

| Resource                    | Link                                                       |
| --------------------------- | ---------------------------------------------------------- |
| VibeSyn platform            | [GitHub](https://github.com/guikunchen/VibeSyn)            |
| VibeSyn companion resources | [GitHub](https://github.com/JieChen2020/VibeSyn-Resources) |
| LabVIEW control software    | [Zenodo](https://doi.org/10.5281/zenodo.23764485)          |
