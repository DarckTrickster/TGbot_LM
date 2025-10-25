# Импорт необходимых библиотек
import os  # Для работы с операционной системой и файлами
import numpy as np  # Для числовых операций с массивами
import tensorflow as tf  # Основной фреймворк для машинного обучения
import matplotlib.pyplot as plt  # Для визуализации данных и изображений
import matplotlib.image as mpimg  # Для работы с изображениями в matplotlib
import argparse  # Для обработки аргументов командной строки
from tensorflow.keras.preprocessing import image  # Для предобработки изображений
from tensorflow.keras.preprocessing.image import ImageDataGenerator  # Для генерации augmented данных

# Основная функция программы
def main(train_dir, valid_dir, test_image_path):
    # Настройка путей к директориям с данными
    # Создание полных путей к поддиректориям с изображениями людей
    train_people_dir = os.path.join(train_dir, 'people')
    train_dolphin_dir = os.path.join(train_dir, 'dolphin')
    valid_people_dir = os.path.join(valid_dir, 'people')
    valid_dolphin_dir = os.path.join(valid_dir, 'dolphin')

    # Вывод статистики по данным
    print('Total training people images:', len(os.listdir(train_people_dir)))
    print('Total training dolphin images:', len(os.listdir(train_dolphin_dir)))
    print('Total validation people images:', len(os.listdir(valid_people_dir)))
    print('Total validation dolphin images:', len(os.listdir(valid_dolphin_dir)))

    # Настройка отображения примеров изображений
    nrows, ncols = 4, 4  # Размер сетки для отображения (4x4)
    fig = plt.gcf()  # Получаем текущую фигуру
    fig.set_size_inches(ncols * 4, nrows * 4)  # Устанавливаем размер фигуры

    # Получаем имена первых 8 изображений каждого класса
    train_people_names = os.listdir(train_people_dir)[:8]
    train_dolphin_names = os.listdir(train_dolphin_dir)[:8]

    # Создаем полные пути к изображениям для отображения
    sample_people_pics = [os.path.join(train_people_dir, fname) for fname in train_people_names]
    sample_dolphin_pics = [os.path.join(train_dolphin_dir, fname) for fname in train_dolphin_names]

    # Отображаем изображения в сетке
    for i, img_path in enumerate(sample_people_pics + sample_dolphin_pics):
        sp = plt.subplot(nrows, ncols, i + 1)  # Создаем подграфик
        sp.axis('Off')  # Отключаем оси
        img = mpimg.imread(img_path)  # Загружаем изображение
        plt.imshow(img)  # Отображаем изображение
    plt.show()  # Показываем все изображения

    # Создаем генераторы данных
    # Генератор для тренировочных данных с нормализацией (приведение значений пикселей к 0-1)
    train_datagen = ImageDataGenerator(rescale=1 / 255)
    # Генератор для валидационных данных
    validation_datagen = ImageDataGenerator(rescale=1 / 255)

    # Генератор тренировочных данных
    train_generator = train_datagen.flow_from_directory(
        train_dir,  # Директория с данными
        classes=['people', 'dolphin'],  # Классы классификации
        target_size=(200, 200),  # Размер, к которому будут приведены все изображения
        batch_size=32,  # Размер пакета (batch)
        class_mode='binary')  # Режим бинарной классификации

    # Генератор валидационных данных
    validation_generator = validation_datagen.flow_from_directory(
        valid_dir,
        classes=['people', 'dolphin'],
        target_size=(200, 200),
        batch_size=16,  # Меньший batch size для валидации
        class_mode='binary',
        shuffle=False)  # Не перемешивать данные для стабильной оценки

    # Создаем модель нейронной сети
    model = tf.keras.models.Sequential([  # Последовательная модель
        # Первый сверточный слой: 32 фильтра 3x3, ReLU активация
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(200, 200, 3)),
        # Слой подвыборки (уменьшение размерности)
        tf.keras.layers.MaxPooling2D(2, 2),
        # Второй сверточный слой: 64 фильтра
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D(2, 2),
        # Третий сверточный слой: 128 фильтров
        tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D(2, 2),
        # Преобразование 3D-представления в 1D-вектор
        tf.keras.layers.Flatten(),
        # Полносвязный слой с 512 нейронами
        tf.keras.layers.Dense(512, activation='relu'),
        # Выходной слой с 1 нейроном и сигмоидной активацией (бинарная классификация)
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])

    # Компиляция модели
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),  # Оптимизатор Adam
                  loss='binary_crossentropy',  # Функция потерь для бинарной классификации
                  metrics=['accuracy'])  # Метрика - точность

    # Вывод информации о модели
    model.summary()

    # Обучение модели
    history = model.fit(
        train_generator,  # Генератор тренировочных данных
        steps_per_epoch=train_generator.samples // train_generator.batch_size,  # Шагов на эпоху
        epochs=20,  # Количество эпох обучения
        validation_data=validation_generator,  # Данные для валидации
        validation_steps=validation_generator.samples // validation_generator.batch_size,
        verbose=1)  # Подробный вывод процесса обучения

    # Сохранение обученной модели
    model.save('people_dolphin_classifier.h5')

    # Классификация тестового изображения
    img = image.load_img(test_image_path, target_size=(200, 200))  # Загрузка изображения
    x = image.img_to_array(img)  # Преобразование в numpy массив
    plt.imshow(x / 255.)  # Отображение изображения (с нормализацией)
    x = np.expand_dims(x, axis=0)  # Добавление размерности batch (1, 200, 200, 3)
    images = np.vstack([x])  # Создание пакета из одного изображения
    classes = model.predict(images, batch_size=10)  # Получение предсказания
    print(classes[0])  # Вывод результата предсказания
    if classes[0] < 0.5:  # Интерпретация результата
        print(f"{test_image_path} is a person")
    else:
        print(f"{test_image_path} is a dolphin")

# Точка входа в программу
if __name__ == "__main__":
    # Настройка парсера аргументов командной строкий
    parser = argparse.ArgumentParser(description='Classify images as people or dolphins')
    # Обязательные аргументы:
    parser.add_argument('--train_dir', type=str, required=True, help='Path to training dataset directory')
    parser.add_argument('--valid_dir', type=str, required=True, help='Path to validation dataset directory')
    parser.add_argument('--test_image', type=str, required=True, help='Path to image file to classify')

    args = parser.parse_args()  # Разбор аргументов

    # Вызов основной функции с переданными аргументами
    main(args.train_dir, args.valid_dir, args.test_image)
