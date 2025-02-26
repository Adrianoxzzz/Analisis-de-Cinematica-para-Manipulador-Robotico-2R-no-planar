#include <TensorFlowLite_ESP32.h>
#include "model_tflite.cc"  // Incluir el archivo generado por xxd

// Definir el tamaño del tensor de entrada
constexpr int inputSize = 3;

// Crear un tensor de entrada
float input[inputSize] = {0.5, 0.2, 0.8};

// Crear un tensor de salida
float output[2];  // Dos salidas para K1 y K2

// Inicializar el intérprete
tflite::MicroInterpreter* interpreter = nullptr;
tflite::ErrorReporter* error_reporter = nullptr;

// Configurar los tensores de entrada y salida
tflite::MicroInterpreter* setupInterpreter() {
  // Crear un intérprete
  static tflite::MicroInterpreter static_interpreter(model_tflite, resolver, tensor_arena, tensor_arena_size, error_reporter);
  interpreter = &static_interpreter;

  // Asignar tensores
  interpreter->AllocateTensors();

  return interpreter;
}

// Función para hacer predicciones
void predict() {
  // Obtener el tensor de entrada
  TfLiteTensor* input_tensor = interpreter->input(0);

  // Copiar los datos de entrada al tensor de entrada
  for (int i = 0; i < inputSize; ++i) {
    input_tensor->data.f[i] = input[i];
  }

  // Ejecutar el intérprete
  interpreter->Invoke();

  // Obtener el tensor de salida
  TfLiteTensor* output_tensor = interpreter->output(0);

  // Copiar los datos de salida
  for (int i = 0; i < 2; ++i) {
    output[i] = output_tensor->data.f[i];
  }

  // Imprimir los resultados
  Serial.print("Predicción para K1: ");
  Serial.println(output[0]);
  Serial.print("Predicción para K2: ");
  Serial.println(output[1]);
}

void setup() {
  // Inicializar la comunicación serial
  Serial.begin(115200);

  // Configurar el intérprete
  setupInterpreter();
}

void loop() {
  // Hacer predicciones
  predict();

  // Esperar un segundo antes de hacer la siguiente predicción
  delay(1000);
}
