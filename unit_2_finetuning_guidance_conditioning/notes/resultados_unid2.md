# Resultados y observaciones experimentales

---

# Comparación DDPM vs DDIM

Durante las pruebas de sampling se comparó el tiempo de inferencia entre:

- DDPM tradicional
- DDIM acelerado

Los resultados obtenidos fueron:

```text
DDPM time: 137.55 segundos
DDIM time: 5.37 segundos
```

---

# Interpretación de resultados

La diferencia de tiempo fue extremadamente grande.

## DDPM

Usó:

```python
num_inference_steps = 1000
```

Esto produjo:
- alta calidad,
- denoising más gradual,
- pero inferencia muy lenta.

Tiempo aproximado:
~137 segundos.

---

## DDIM

Usó:

```python
num_inference_steps = 40
```

Esto produjo:
- imágenes razonablemente buenas,
- mucho menor costo computacional,
- inferencia significativamente más rápida.

Tiempo aproximado:
~5 segundos.

---

# Conclusión principal

DDIM logró acelerar la generación aproximadamente:

\[
\frac{137.55}{5.37} \approx 25.6
\]

es decir:
más de 25 veces más rápido que DDPM.

---

# Qué demuestra este experimento

El scheduler afecta directamente:

- velocidad
- eficiencia
- calidad
- costo computacional

Esto demuestra que:
el UNet no es el único componente importante del modelo diffusion.

El scheduler tiene un impacto crítico en la inferencia.

---

# Observaciones sobre calidad visual

Durante las pruebas se observó que:

## Con pocos steps

Las imágenes:
- aparecían más rápido,
- pero con menos detalle,
- más borrosas,
- y con posibles artefactos.

---

## Con más steps

Las imágenes:
- tenían mejor refinamiento,
- mejor coherencia visual,
- detalles más definidos,
- pero el costo computacional aumentaba significativamente.

---

# Observación importante sobre diffusion

Se observó claramente que diffusion:
- no genera imágenes instantáneamente,
- sino mediante refinamiento iterativo.

Las primeras iteraciones:
- eliminan ruido grueso,
- crean estructura general.

Las últimas iteraciones:
- refinan detalles,
- mejoran textura,
- estabilizan la imagen.

---

# Resultados del fine-tuning

Durante el entrenamiento del DDPM:

- la loss disminuyó gradualmente,
- aunque con oscilaciones debido al carácter estocástico del problema.

Las imágenes generadas después del entrenamiento:
- aún eran borrosas,
- parcialmente abstractas,
- pero mostraban patrones visuales relacionados con el dataset.

---

# Interpretación del fine-tuning

Esto confirmó que:

- diffusion requiere mucho entrenamiento,
- datasets grandes,
- y alta capacidad computacional.

Con:
- pocas épocas,
- datasets pequeños,
- UNets reducidas,

el modelo todavía no aprende distribuciones visuales complejas completamente.

---

# Resultados de color guidance

Durante las pruebas de color guidance se observó que:

## Guidance bajo

- imágenes más naturales,
- menor control sobre color dominante.

---

## Guidance alto

- color objetivo más evidente,
- pero mayor inestabilidad visual,
- aparición de artefactos.

---

# Interpretación

Esto demuestra que:
el sampling diffusion puede modificarse usando gradientes externos sin reentrenar el modelo.

---

# Resultados de CLIP guidance

En CLIP guidance se observó que:

- las imágenes comenzaban a alinearse semánticamente con el prompt,
- pero el proceso era mucho más lento,
- y consumía considerable memoria.

---

# Observación importante

CLIP guidance puro:
- es funcional conceptualmente,
- pero poco eficiente comparado con Stable Diffusion moderno.

Esto ayuda a entender por qué:
- classifier-free guidance,
- latent diffusion,
- conditioning integrado,

reemplazaron muchas técnicas antiguas.

---

# Resultados de Gradio

La interfaz Gradio permitió:

- interactuar dinámicamente con Stable Diffusion,
- modificar prompts,
- cambiar guidance scale,
- variar inference steps.

---

# Limitaciones observadas

Durante las pruebas:
- el consumo de VRAM aumentó significativamente,
- algunas generaciones fueron lentas,
- y el rendimiento dependía completamente del runtime de Colab.

---

# Conclusión experimental general

Los experimentos realizados demostraron que:

1. Diffusion es altamente flexible.
2. El scheduler afecta enormemente la eficiencia.
3. Guidance permite controlar generación sin reentrenar.
4. Fine-tuning diffusion es computacionalmente costoso.
5. Stable Diffusion moderno optimiza muchas limitaciones históricas.
6. La generación diffusion depende completamente del proceso iterativo de denoising.