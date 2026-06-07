import os
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, fbeta_score


def configure_gpu():
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print('GPU detectada y configurada:', [gpu.name for gpu in gpus])
        except RuntimeError as e:
            print('Error al configurar GPU:', e)
    else:
        print('No se detectó GPU. Usando CPU.')


def build_model(input_shape=(224, 224, 3), num_classes=4):
    base_model = MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights='imagenet'
    )
    base_model.trainable = False

    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax')
    ])
    return model


def create_data_generators(base_dir, image_size=(224, 224), batch_size=32):
    train_dir = os.path.join(base_dir, 'train')
    val_dir = os.path.join(base_dir, 'val')
    test_dir = os.path.join(base_dir, 'test')

    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        rotation_range=20,
        zoom_range=0.15,
        horizontal_flip=True,
        fill_mode='nearest'
    )

    eval_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input
    )

    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=image_size,
        batch_size=batch_size,
        class_mode='sparse',
        shuffle=True,
        classes=['Huachinango', 'Robalo', 'Sierra', 'Tilapia']
    )

    val_generator = eval_datagen.flow_from_directory(
        val_dir,
        target_size=image_size,
        batch_size=batch_size,
        class_mode='sparse',
        shuffle=False,
        classes=['Huachinango', 'Robalo', 'Sierra', 'Tilapia']
    )

    test_generator = eval_datagen.flow_from_directory(
        test_dir,
        target_size=image_size,
        batch_size=batch_size,
        class_mode='sparse',
        shuffle=False,
        classes=['Huachinango', 'Robalo', 'Sierra', 'Tilapia']
    )

    print('Clases:', train_generator.class_indices)
    return train_generator, val_generator, test_generator


def plot_history(history):
    acc = history.history.get('accuracy', [])
    val_acc = history.history.get('val_accuracy', [])
    loss = history.history.get('loss', [])
    val_loss = history.history.get('val_loss', [])

    epochs = range(1, len(acc) + 1)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, acc, 'bo-', label='Train Accuracy')
    plt.plot(epochs, val_acc, 'ro-', label='Val Accuracy')
    plt.title('Precisión durante el entrenamiento')
    plt.xlabel('Épocas')
    plt.ylabel('Precisión')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, loss, 'bo-', label='Train Loss')
    plt.plot(epochs, val_loss, 'ro-', label='Val Loss')
    plt.title('Pérdida durante el entrenamiento')
    plt.xlabel('Épocas')
    plt.ylabel('Pérdida')
    plt.legend()

    plt.tight_layout()
    plt.savefig('training_history.png')
    plt.show()


def evaluate_with_metrics(model, generator):
    y_true = generator.classes
    steps = int(tf.math.ceil(len(y_true) / generator.batch_size))
    y_pred_probs = model.predict(generator, steps=steps, verbose=1)
    y_pred = y_pred_probs.argmax(axis=1)

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='macro', zero_division=0)
    recall = recall_score(y_true, y_pred, average='macro', zero_division=0)
    f2 = fbeta_score(y_true, y_pred, beta=2, average='macro', zero_division=0)

    return accuracy, precision, recall, f2


def convert_to_tflite(model, output_path='fish_classifier_v1.tflite'):
    concrete_func = tf.function(lambda x: model(x))
    concrete_func = concrete_func.get_concrete_function(
        tf.TensorSpec([1, 224, 224, 3], tf.float32)
    )

    converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete_func])
    converter.inference_input_type = tf.float32
    converter.inference_output_type = tf.float32
    tflite_model = converter.convert()

    with open(output_path, 'wb') as f:
        f.write(tflite_model)

    print('Modelo TFLite guardado en:', output_path)


def main():
    configure_gpu()

    base_dir = 'Dataset_Pescados_Final'
    image_size = (224, 224)
    batch_size = 32
    epochs = 10

    train_generator, val_generator, test_generator = create_data_generators(
        base_dir,
        image_size=image_size,
        batch_size=batch_size
    )

    model = build_model(input_shape=(224, 224, 3), num_classes=4)

    model.compile(
        optimizer=optimizers.Adam(),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=['accuracy']
    )

    model.summary()

    history = model.fit(
        train_generator,
        epochs=epochs,
        validation_data=val_generator,
        workers=4,
        use_multiprocessing=False
    )

    model.save('fish_classifier_mobilenetv2.h5')
    print('Modelo Keras guardado en fish_classifier_mobilenetv2.h5')

    accuracy, precision, recall, f2 = evaluate_with_metrics(model, test_generator)
    print('\nMétricas en conjunto TEST:')
    print(f'  Accuracy:  {accuracy:.4f}')
    print(f'  Precision: {precision:.4f}')
    print(f'  Recall:    {recall:.4f}')
    print(f'  F2 score:  {f2:.4f}')

    convert_to_tflite(model, output_path='fish_classifier_v1.tflite')

    plot_history(history)


if __name__ == '__main__':
    main()
