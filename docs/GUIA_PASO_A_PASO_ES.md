# Guia Paso A Paso (Para Principiantes)

Esta guia es para entrenar `Savage AI LLM` gratis en web aunque no tengas experiencia.

## 0) Antes de empezar

Necesitas:
- Una cuenta de Google.
- Tu proyecto en GitHub (repo con este codigo).

Si no tienes repo en GitHub:
1. Crea uno nuevo en GitHub.
2. Sube esta carpeta `SavageLLM` completa.
3. Copia la URL del repo (ejemplo: `https://github.com/usuario/SavageLLM.git`).

## 1) Abrir Colab y activar GPU

1. Entra a https://colab.research.google.com
2. Crea notebook nuevo.
3. Arriba: `Runtime` -> `Change runtime type`.
4. En `Hardware accelerator`, selecciona `GPU`.
5. Guarda.

## 2) Cargar el notebook ya preparado

Opcion A (recomendada):
1. En Colab: `File` -> `Upload notebook`.
2. Sube [savage_free_web_train_colab.ipynb](/c:/Users/SEBA/Downloads/SavageLLM/notebooks/savage_free_web_train_colab.ipynb).

Opcion B:
1. Abre el notebook desde tu repo en GitHub con Colab.

## 3) Editar solo 4 valores

En la celda de configuracion cambia:
- `REPO_URL`: URL de tu repo GitHub.
- `REPO_DIR`: nombre de carpeta del repo (normalmente `SavageLLM`).
- `USE_DRIVE`: `True` para guardar progreso en Google Drive.
- `DRIVE_PROJECT_DIR`: deja `/content/drive/MyDrive/SavageLLM`.

## 4) Ejecutar celdas en orden

1. Celda `nvidia-smi`: confirma que veas una GPU.
2. Celda de mount/clone/install: monta Drive, clona repo e instala dependencias.
3. Celda de `raw_files`: crea carpeta para tus archivos propios.
4. Celda de configs runtime: adapta rutas automaticamente.
5. Celda `prepare_web_mix.py`: crea tokenizer + `train.bin` + `val.bin`.
6. Celda `train_resume.py`: empieza entrenamiento y guarda checkpoints.
7. Celda de `evaluate.py`: calcula perdida/perplexity.
8. Celda de `generate.py`: genera texto con tu modelo.

## 5) Donde quedan los archivos

Si `USE_DRIVE=True`, quedan en:
- `MyDrive/SavageLLM/data/web_free_mix/`
- `MyDrive/SavageLLM/runs/savage_web_free_colab/checkpoints/`

Checkpoint principal:
- `best.pt` (mejor segun validacion)
- `last.pt` (ultimo estado para continuar)

## 6) Como continuar entrenamiento otro dia

1. Vuelve a abrir Colab.
2. Ejecuta las mismas celdas en orden.
3. `train_resume.py` detecta `last.pt` y continua solo.

## 7) Agregar tus propios archivos (opcional)

Pon archivos en:
- `MyDrive/SavageLLM/data/raw_files/` (si `USE_DRIVE=True`)

Formatos soportados:
- `.txt`, `.md`, `.rst`, `.py`, `.ipynb`, `.json`, `.csv`, `.tex`, `.html`
- `.js`, `.ts`, `.java`, `.cpp`, `.go`, `.rs`, `.sql`, `.sh`, `.yaml`, `.yml`

## 8) Que esperar en plan gratis

- La GPU puede cambiar segun disponibilidad.
- Las sesiones pueden cortarse por limite de tiempo.
- Por eso usamos auto-resume + guardado en Drive.

## 9) Si algo falla

Errores comunes:
1. `Repository not found`: `REPO_URL` mal escrito o repo privado sin permiso.
2. `No CUDA GPUs are available`: no activaste GPU en runtime.
3. `No existe ... best.pt`: aun no termino suficiente entrenamiento para generar best checkpoint.
4. Timeout de sesion: vuelve a abrir y corre de nuevo, se reanuda con `last.pt`.

