# Diffusion Models Course — Deep Learning 2026

Repositorio académico desarrollado durante el curso de modelos de difusión basado en el curso oficial de Hugging Face:

:contentReference[oaicite:0]{index=0}

---

# Objetivo del proyecto

El objetivo principal de este proyecto fue estudiar, implementar y analizar modelos de difusión modernos utilizando:
- PyTorch
- Hugging Face Diffusers
- Stable Diffusion
- ControlNet
- Audio Diffusion
- Fine-tuning
- Técnicas de conditioning y guidance

A lo largo del curso se desarrollaron:
- notebooks prácticos,
- experimentos,
- análisis teóricos,
- entrenamiento de modelos,
- generación de imágenes,
- edición de imágenes,
- y generación de audio.

---

# Contenido del repositorio

```text
diffusion-models-course/
│
├── unit_1_introduction_to_diffusion/
├── unit_2_finetuning_guidance_conditioning/
├── unit_3_stable_diffusion/
├── unit_4_advanced_diffusion/
│
├── README.md
└── requirements.txt
```

---

# Unit 1 — Introduction to Diffusion

## Temas trabajados

- Forward diffusion
- Reverse diffusion
- Noise prediction
- DDPM
- DDIM
- Schedulers
- UNet architecture
- Diffusion training loops
- Sampling
- Construcción de diffusion models desde cero

## Conceptos principales

- Los modelos diffusion aprenden a predecir ruido.
- El proceso generativo se basa en denoising iterativo.
- El scheduler controla la dinámica temporal del ruido.
- El UNet es el núcleo del proceso de predicción.

---

# Unit 2 — Fine-tuning, Guidance and Conditioning

## Temas trabajados

- DDIM Sampling
- Fine-tuning de DDPMs
- Gradient Accumulation
- Color Guidance
- CLIP Guidance
- Integración con Gradio

## Conceptos principales

- Fine-tuning de modelos preentrenados.
- Guidance para controlar generación.
- Uso de embeddings CLIP.
- Técnicas para reducir consumo de memoria.
- Interfaces interactivas para inference.

---

# Unit 3 — Stable Diffusion

## Temas trabajados

- Stable Diffusion Pipeline
- Inpainting
- ControlNet
- Training
- Fine-tuning

## Conceptos principales

- Stable Diffusion opera en espacio latente.
- Uso de VAE para compresión.
- Conditioning mediante CLIP embeddings.
- Control estructural con ControlNet.
- Entrenamiento y adaptación de modelos diffusion.

---

# Unit 4 — Advanced Diffusion

## Temas trabajados

- Diffusion for Audio
- DDIM Inversion
- Audio Spectrograms
- Audio Conditioning

## Conceptos principales

- Extensión de diffusion a audio.
- Uso de Mel Spectrograms.
- Conversión audio ↔ representación 2D.
- Inversión diffusion para edición de imágenes.
- Reutilización de UNets y schedulers en múltiples dominios.

---

# Herramientas utilizadas

## Frameworks y librerías

- PyTorch
- Diffusers
- Transformers
- Accelerate
- Torchaudio
- Librosa
- Gradio
- Matplotlib
- PIL

---

# Arquitecturas estudiadas

- DDPM
- DDIM
- Stable Diffusion
- ControlNet
- UNet
- VAE
- CLIP

---

# Conceptos aprendidos

## Diffusion Models
- Forward diffusion
- Reverse diffusion
- Noise scheduling
- Denoising

## Stable Diffusion
- Latent diffusion
- CLIP conditioning
- VAE compression
- Guidance scale

## Conditioning
- Text conditioning
- Structural conditioning
- Image conditioning
- Audio conditioning

## Training
- Fine-tuning
- Gradient accumulation
- Noise prediction
- MSE loss

---

# Resultados obtenidos

Durante el desarrollo del proyecto se realizaron:
- generación de imágenes con Stable Diffusion,
- inpainting,
- ControlNet conditioning,
- fine-tuning de modelos diffusion,
- generación de audio mediante spectrogramas,
- análisis de schedulers y guidance.

---

# Observaciones importantes

- Los modelos diffusion requieren alto costo computacional.
- Stable Diffusion reduce costo mediante latent space.
- El guidance scale afecta directamente fidelidad y diversidad.
- Audio diffusion reutiliza la lógica de diffusion de imágenes usando spectrogramas.
- Fine-tuning permite adaptar modelos sin entrenar desde cero.

---

# Limitaciones

- Entrenamiento realizado principalmente en Google Colab.
- Recursos limitados de GPU (Tesla T4).
- Fine-tuning simplificado por restricciones computacionales.
- Algunos notebooks fueron adaptados para compatibilidad y estabilidad.

---

# Entorno de desarrollo

- Python 3.12
- Google Colab
- CUDA
- Tesla T4 GPU

---

# Instalación

```bash
pip install -r requirements.txt
```

---

# Ejecución

Abrir los notebooks `.ipynb` en:
- Google Colab
- Jupyter Notebook
- VSCode

---

# Referencias

## Curso principal

:contentReference[oaicite:1]{index=1}

---

# Autor

Proyecto académico desarrollado para la asignatura:
- Deep Learning 2026

Universidad Externado de Colombia