
const MODEL_URL = "./modelo_tfjs/model.json";

// Orden de clases del archivo modelos/clases.json
const CLASSES = ["metal", "papel", "plastico"];

let model = null;
let imageReady = false;

const imageInput = document.getElementById("imageInput");
const preview = document.getElementById("preview");
const predictButton = document.getElementById("predictButton");
const status = document.getElementById("status");
const result = document.getElementById("result");

// Cargar modelo TensorFlow.js
async function loadModel() {
    try {
        model = await tf.loadGraphModel(MODEL_URL);
        status.textContent = "Modelo cargado correctamente. Selecciona una imagen.";
        updateButton();
    } catch (error) {
        console.error(error);
        status.textContent = "Error al cargar el modelo. Verifica la carpeta modelo_tfjs.";
    }
}

// Seleccionar imagen
imageInput.addEventListener("change", (event) => {
    const file = event.target.files[0];

    if (!file) return;

    if (!file.type.startsWith("image/")) {
        status.textContent = "Selecciona un archivo de imagen válido.";
        return;
    }

    preview.onload = () => {
        imageReady = true;
        result.textContent = "";
        status.textContent = "Imagen lista para clasificar.";
        updateButton();
    };

    preview.onerror = () => {
        imageReady = false;
        status.textContent = "No se pudo cargar la imagen.";
        updateButton();
    };

    preview.src = URL.createObjectURL(file);
    preview.style.display = "block";
});

// Activar botón cuando el modelo y la imagen estén listos
function updateButton() {
    predictButton.disabled = !(model && imageReady);
}

// Clasificar imagen
async function classifyImage() {
    if (!model || !imageReady) return;

    let inputTensor;
    let outputs = [];

    predictButton.disabled = true;
    status.textContent = "Analizando imagen...";
    result.textContent = "";

    try {
        inputTensor = tf.tidy(() => {
            return tf.browser.fromPixels(preview)
                .resizeBilinear([128, 128])
                .toFloat()
                .div(255)
                .expandDims(0);
        });

        const prediction = await model.executeAsync(inputTensor);

        if (Array.isArray(prediction)) {
            outputs = prediction;
        } else if (prediction instanceof tf.Tensor) {
            outputs = [prediction];
        } else {
            outputs = Object.values(prediction);
        }

        if (outputs.length === 0) {
            throw new Error("El modelo no devolvió resultados.");
        }

        const probabilities = await outputs[0].data();

        if (probabilities.length !== CLASSES.length) {
            throw new Error("La cantidad de resultados no coincide con las clases.");
        }

        const maxIndex = probabilities.indexOf(
            Math.max(...probabilities)
        );

        const confidence = (probabilities[maxIndex] * 100).toFixed(2);

        result.textContent =
            `Resultado: ${CLASSES[maxIndex].toUpperCase()}`;

        status.textContent =
            `Confianza del modelo: ${confidence}%`;

    } catch (error) {
        console.error(error);
        status.textContent = "Error durante la clasificación: " + error.message;
    } finally {
        if (inputTensor) inputTensor.dispose();
        outputs.forEach(tensor => tensor.dispose());

        updateButton();
    }
}

predictButton.addEventListener("click", classifyImage);

// Iniciar aplicación
loadModel();
