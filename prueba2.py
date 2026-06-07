import tensorflow as tf
interpreter = tf.lite.Interpreter(model_path='model.tflite')
interpreter.allocate_tensors()
print(interpreter.get_input_details())   # → shape: [1, 224, 224, 3]
print(interpreter.get_output_details())  # → shape: [1, 30]