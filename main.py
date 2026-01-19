import glob
import os

import keras.initializers
import keras.layers
import tensorflow as tf

import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

import pydot
import pydotplus
import graphviz

CLASSES = 4

COLORS = [
    'black','red', 'blue', 'green',
    'orange'
]

SAMPLE_SIZE = (256, 256)

OUTPUT_SIZE = (900, 1440)


def load_img(img, mask):
    """
    Простая загрузка с правильными размерами
    """
    # Загрузка изображения
    img = tf.io.read_file(img)
    img = tf.io.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, SAMPLE_SIZE)
    img = tf.cast(img, tf.float32) / 255.0

    # Загрузка маски
    mask = tf.io.read_file(mask)
    mask = tf.io.decode_png(mask, channels=1)

    mask = tf.image.resize(mask, SAMPLE_SIZE)
    mask = tf.cast(mask, tf.float32)

    # Создаем простую one-hot маску
    # Все что > 0.5 - класс 1, все что <= 0.5 - класс 0
    # Классы 2 и 3 всегда 0

    # Создаем маску для класса 1
    class1 = tf.where(mask > 0.5, 1.0, 0.0)
    # Фон = не класс 1
    background = 1.0 - class1

    # Объединяем
    masks = tf.concat([
        background[..., 0:1],  # Класс 0, фон
        class1[..., 0:1],  # Класс 1, объект
        tf.zeros_like(background[..., 0:1]),  # Класс 2
        tf.zeros_like(background[..., 0:1])  # Класс 3
    ], axis=-1)

    return img, masks


def augmentate_img(img, masks):
    """Аугментация изображения и маски"""
    # Случайное отражение
    if tf.random.uniform(()) > 0.5:
        img = tf.image.flip_left_right(img)
        masks = tf.image.flip_left_right(masks)

    # Случайный кроп
    crop_size = tf.random.uniform((), 0.5, 1.0)  # Кроп от 50% до 100%

    # Вычисляем новые размеры
    height = tf.shape(img)[0]
    width = tf.shape(img)[1]

    new_height = tf.cast(tf.cast(height, tf.float32) * crop_size, tf.int32)
    new_width = tf.cast(tf.cast(width, tf.float32) * crop_size, tf.int32)

    # Случайная позиция для кропа
    offset_height = tf.random.uniform((), 0, height - new_height, dtype=tf.int32)
    offset_width = tf.random.uniform((), 0, width - new_width, dtype=tf.int32)

    # Кроп изображения и маски
    img = tf.image.crop_to_bounding_box(
        img, offset_height, offset_width, new_height, new_width
    )
    masks = tf.image.crop_to_bounding_box(
        masks, offset_height, offset_width, new_height, new_width
    )

    # Ресайз к финальному размеру
    img = tf.image.resize(img, SAMPLE_SIZE)
    masks = tf.image.resize(masks, SAMPLE_SIZE)

    # Убрать print или использовать tf.print
    # print(f"load_img: Image shape after resize: {img.shape}, Mask shape after resize: {masks.shape}")

    return img, masks


def input_layer():
    return keras.layers.Input(shape=SAMPLE_SIZE + (3,))


def downsample_block(filters, size, batch_norm=True):
    initializer = tf.keras.initializers.GlorotNormal()

    result = keras.Sequential()

    result.add(tf.keras.layers.Conv2D(filters, size, strides=2, padding='same',
                                      kernel_initializer=initializer, use_bias=False))

    if batch_norm:
        result.add(keras.layers.BatchNormalization())

    result.add(keras.layers.LeakyReLU())
    return result


def upsample_block(filters, size, dropout=False):
    initializer = tf.keras.initializers.GlorotNormal()

    result = tf.keras.Sequential()

    result.add(
        tf.keras.layers.Conv2DTranspose(filters, size, strides=2, padding='same',
                                        kernel_initializer=initializer, use_bias=False))

    result.add(tf.keras.layers.BatchNormalization())

    if dropout:
        result.add(tf.keras.layers.Dropout(0.25))

    result.add(tf.keras.layers.ReLU())
    return result


def output_layer(size):
    initializer = tf.keras.initializers.GlorotNormal()
    return tf.keras.layers.Conv2DTranspose(CLASSES, size, strides=2, padding='same',
                                           kernel_initializer=initializer, activation='sigmoid')


def process_video_with_model(model, video_path, output_path, frame_skip=1):
    """
    Обработка видео с использованием обученной модели

    Args:
        model: обученная модель U-Net
        video_path: путь к входному видео
        output_path: путь для сохранения результата (должен включать имя файла и расширение)
        frame_skip: обрабатывать каждый N-й кадр
    """
    # Проверяем, что output_path это файл, а не папка
    if os.path.isdir(output_path):
        # Если указана папка, создаем имя файла автоматически
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        output_path = os.path.join(output_path, f"segmented_{video_name}.mp4")
        print(f"⚠️  Вы указали папку. Файл будет сохранен как: {output_path}")

    # Проверяем расширение
    if not output_path.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
        output_path = output_path + '.mp4'
        print(f"⚠️  Добавлено расширение .mp4: {output_path}")

    # Создаем папку если нужно
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
        print(f"📁 Создана папка: {output_dir}")

    # Открываем видео
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"❌ Не удалось открыть видео: {video_path}")
        return

    # Получаем параметры видео
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"📹 Информация о видео:")
    print(f"   Входной файл: {video_path}")
    print(f"   Выходной файл: {output_path}")
    print(f"   Размер: {width}x{height}")
    print(f"   FPS: {fps}")
    print(f"   Всего кадров: {total_frames}")
    print(f"   Обрабатывать каждый {frame_skip}-й кадр")

    # Создаем VideoWriter для сохранения результата
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # Кодек для MP4
    out = cv2.VideoWriter(output_path, fourcc, max(1, fps // frame_skip), (width, height))

    if not out.isOpened():
        print(f"❌ Не удалось создать VideoWriter для: {output_path}")
        print(f"   Проверьте права доступа к папке: {output_dir}")
        cap.release()
        return

    frame_count = 0
    processed_frames = 0

    print("\n⏳ Начинаю обработку...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Пропускаем кадры если нужно
        if frame_count % frame_skip != 0:
            frame_count += 1
            continue

        # Конвертируем BGR в RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Подготавливаем изображение для модели
        input_image = prepare_image_for_model(frame_rgb, SAMPLE_SIZE)

        # Получаем предсказание от модели
        prediction = model.predict(input_image, verbose=0)

        # Создаем визуализацию
        result_frame = visualize_prediction(frame_rgb, prediction[0])

        # Конвертируем обратно в BGR для сохранения
        result_bgr = cv2.cvtColor(result_frame, cv2.COLOR_RGB2BGR)

        # Сохраняем кадр
        out.write(result_bgr)

        # Прогресс
        processed_frames += 1
        if processed_frames % 10 == 0:
            progress = (processed_frames / (total_frames // frame_skip)) * 100
            print(f"   Обработано: {processed_frames}/{total_frames // frame_skip} ({progress:.1f}%)")

        frame_count += 1

    # Освобождаем ресурсы
    cap.release()
    out.release()
    cv2.destroyAllWindows()

    # Проверяем сохраненный файл
    if os.path.exists(output_path):
        file_size = os.path.getsize(output_path) / (1024 * 1024)  # в MB
        print(f"\n✅ Видео успешно сохранено!")
        print(f"   Путь: {output_path}")
        print(f"   Размер: {file_size:.2f} MB")
        print(f"   Обработано кадров: {processed_frames}")
    else:
        print(f"\n❌ Ошибка: файл не был сохранен!")
        print(f"   Ожидаемый путь: {output_path}")
        print("   Возможные причины:")
        print("   1. Нет прав на запись в папку")
        print("   2. Недостаточно места на диске")
        print("   3. Проблема с кодеком")


def prepare_image_for_model(image, target_size):
    """
    Подготовка изображения для модели
    """
    # Ресайз до размера модели
    image_resized = tf.image.resize(image, target_size)

    # Нормализация
    image_resized = tf.cast(image_resized, tf.float32) / 255.0

    # Добавляем batch dimension
    image_batch = tf.expand_dims(image_resized, axis=0)

    return image_batch


def visualize_prediction(original_image, prediction_mask, alpha=0.5):
    """
    Визуализация предсказания на оригинальном изображении

    Args:
        original_image: оригинальное изображение (H, W, 3)
        prediction_mask: маска предсказания (H, W, CLASSES)
        alpha: прозрачность наложения
    """
    # Получаем размеры
    orig_h, orig_w = original_image.shape[:2]

    # Ресайзим маску к оригинальному размеру
    if prediction_mask.shape[:2] != (orig_h, orig_w):
        prediction_mask = tf.image.resize(prediction_mask, (orig_h, orig_w))

    # Преобразуем one-hot в class indices
    class_indices = tf.argmax(prediction_mask, axis=-1)

    # Создаем цветную маску
    colored_mask = np.zeros((orig_h, orig_w, 3), dtype=np.uint8)

    # Раскрашиваем каждый класс
    for class_id in range(CLASSES):
        mask = (class_indices == class_id).numpy()

        if np.any(mask):
            # Получаем цвет для класса
            if class_id < len(COLORS):
                color_name = COLORS[class_id]
            else:
                color_name = 'white'

            # Преобразуем название цвета в BGR
            color_map = {
                'red': (0, 0, 255),
                'blue': (255, 0, 0),
                'green': (0, 255, 0),
                'orange': (0, 165, 255),
                'yellow': (0, 255, 255),
                'purple': (255, 0, 255),
                'white': (255, 255, 255),
                'black': (0, 0, 0),
            }

            color = color_map.get(color_name, (255, 255, 255))
            colored_mask[mask] = color

    # Накладываем маску на оригинальное изображение
    result = cv2.addWeighted(original_image, 1 - alpha, colored_mask, alpha, 0)

    # Добавляем легенду
    result = add_legend(result)

    return result


def add_legend(image):
    """
    Добавляет легенду с цветами классов
    """
    h, w = image.shape[:2]

    # Создаем панель для легенды
    legend_height = 50
    legend = np.zeros((legend_height, w, 3), dtype=np.uint8)
    legend[:] = (40, 40, 40)  # Темно-серый фон

    # Вычисляем размер блока для каждого класса
    block_width = w // (CLASSES + 1)

    for i in range(CLASSES):
        # Координаты блока
        x_start = (i + 1) * block_width - block_width // 2
        x_end = x_start + 30

        # Цвет класса
        color_name = COLORS[i] if i < len(COLORS) else f'Class {i}'
        color_map = {
            'red': (0, 0, 255),
            'blue': (255, 0, 0),
            'green': (0, 255, 0),
            'orange': (0, 165, 255)
        }
        color = color_map.get(color_name, (255, 255, 255))

        # Рисуем цветной прямоугольник
        cv2.rectangle(legend, (x_start, 10), (x_end, 30), color, -1)

        # Добавляем текст
        cv2.putText(legend, f'Class {i}', (x_start, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # Объединяем с основным изображением
    result = np.vstack([image, legend])

    return result

def test_on_image(model, image_path, save_path=None):
    """
    Тестирование модели на одном изображении
    """
    # Загружаем изображение
    img = cv2.imread(image_path)
    if img is None:
        print(f"Не удалось загрузить изображение: {image_path}")
        return

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Подготавливаем для модели
    input_img = prepare_image_for_model(img_rgb, SAMPLE_SIZE)

    # Получаем предсказание
    prediction = model.predict(input_img, verbose=0)[0]

    # Визуализируем результат
    result = visualize_prediction(img_rgb, prediction)

    # Показываем результат
    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.imshow(img_rgb)
    plt.title('Оригинальное изображение')
    plt.axis('off')

    plt.subplot(1, 3, 2)
    # Показываем маску предсказания
    mask_vis = tf.argmax(prediction, axis=-1)
    plt.imshow(mask_vis, cmap='viridis')
    plt.title('Предсказанная маска')
    plt.colorbar()
    plt.axis('off')

    plt.subplot(1, 3, 3)
    plt.imshow(result)
    plt.title('Результат сегментации')
    plt.axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
        print(f"Результат сохранен: {save_path}")

    plt.show()

    return result

def real_time_segmentation(model, camera_id=0):
    """
    Сегментация в реальном времени с веб-камеры
    """
    cap = cv2.VideoCapture(camera_id)

    if not cap.isOpened():
        print("Не удалось открыть камеру")
        return

    print("Режим реального времени. Нажмите 'q' для выхода, 's' для сохранения кадра")
    print("Нажмите 'p' для паузы")

    paused = False
    frame_count = 0

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                print("Не удалось получить кадр с камеры")
                break

            # Конвертируем BGR в RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Подготавливаем для модели (можно уменьшить размер для скорости)
            small_frame = cv2.resize(frame_rgb, SAMPLE_SIZE)
            input_img = tf.expand_dims(small_frame, axis=0)
            input_img = tf.cast(input_img, tf.float32) / 255.0

            # Предсказание
            prediction = model.predict(input_img, verbose=0)[0]

            # Визуализация
            result = visualize_prediction(frame_rgb, prediction)

            # Конвертируем обратно в BGR для отображения
            result_bgr = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)

            # Показываем FPS
            fps = cap.get(cv2.CAP_PROP_FPS)
            cv2.putText(result_bgr, f"FPS: {fps:.1f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            cv2.imshow('Real-time Segmentation', result_bgr)

            frame_count += 1

        # Обработка клавиш
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):  # Выход
            break
        elif key == ord('p'):  # Пауза/продолжить
            paused = not paused
            print(f"{'Пауза' if paused else 'Продолжение'}")
        elif key == ord('s'):  # Сохранить кадр
            save_name = f'frame_{frame_count:04d}.png'
            cv2.imwrite(save_name, result_bgr)
            print(f"Кадр сохранен: {save_name}")

    cap.release()
    cv2.destroyAllWindows()

def dice_mc_metric(y_true, y_pred):
    """Упрощенная метрика Dice для нескольких классов"""
    # Сглаживание для стабильности вычислений
    smooth = 1e-6

    # Flatten для каждого класса
    y_true_f = tf.reshape(y_true, [-1, CLASSES])
    y_pred_f = tf.reshape(y_pred, [-1, CLASSES])

    # Вычисляем intersection и union для каждого класса
    intersection = tf.reduce_sum(y_true_f * y_pred_f, axis=0)
    union = tf.reduce_sum(y_true_f, axis=0) + tf.reduce_sum(y_pred_f, axis=0)

    # Dice coefficient для каждого класса
    dice_per_class = (2. * intersection + smooth) / (union + smooth)

    # Среднее по всем классам (можно использовать weighted average если нужно)
    avg_dice = tf.reduce_mean(dice_per_class)

    return avg_dice

def dice_mc_loss(y_true, y_pred):
    return 1.0 - dice_mc_metric(y_true, y_pred)

def dice_bce_mc_loss(y_true, y_pred):
    dice_loss_value = dice_mc_loss(y_true, y_pred)
    bce_loss_value = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    bce_loss_value = tf.reduce_mean(bce_loss_value)  # Усредняем по всем элементам

    return 0.3 * dice_loss_value + bce_loss_value

def main():
    images = glob.glob("C:/Users/Admin/Desktop/computer_vision/train/*.jpg")
    masks = glob.glob("C:/Users/Admin/Desktop/computer_vision/masks/*.png")

    dataset_img = tf.data.Dataset.from_tensor_slices(images)
    dataset_mask = tf.data.Dataset.from_tensor_slices(masks)

    dataset = tf.data.Dataset.zip((dataset_img, dataset_mask))

    dataset = dataset.map(load_img, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.repeat()
    dataset = dataset.map(augmentate_img, num_parallel_calls=tf.data.AUTOTUNE)
    #Илья, не дури голову, займись работой
    train_dataset = dataset.take(2000).cache()
    test_dataset = dataset.skip(2000).take(100).cache()

    train_dataset = train_dataset.batch(24)
    test_dataset = test_dataset.batch(24)

    """"С помощью массивов реализуем энкодер и декодер нашей сети. Это поможет на в реализации принципа skip 
    connection """

    inp_layer = input_layer()

    """Реализуем энкодер"""
    downsample_stack = [
        downsample_block(64, 4, batch_norm=False),
        downsample_block(128, 4),
        downsample_block(256, 4),
        downsample_block(512, 4),
        downsample_block(512, 4),
        downsample_block(512, 4),
        downsample_block(512, 4),
    ]

    """"Реализуем декодер"""

    upsample_stack = [
        upsample_block(512, 4, dropout=True),
        upsample_block(512, 4, dropout=True),
        upsample_block(512, 4, dropout=True),
        upsample_block(256, 4),
        upsample_block(128, 4),
        upsample_block(64, 4),
    ]

    out_layer = output_layer(4)

    """Реализуем skip connections"""

    x = inp_layer

    downsample_skips = []

    for block in downsample_stack:
        x = block(x)
        downsample_skips.append(x)

    downsample_skips = reversed(downsample_skips[:-1])

    for up_block, down_block in zip(upsample_stack, downsample_skips):
        x = up_block(x)
        x = tf.keras.layers.Concatenate()([x, down_block])

    out_layer = out_layer(x)

    unet_like = tf.keras.Model(inputs=inp_layer, outputs=out_layer)

#    tf.keras.utils.plot_model(unet_like, show_shapes=True, dpi=72)

    """Определим функцию потерь"""

    """Компилируем модель"""

    unet_like.compile(optimizer='adam', loss=[dice_bce_mc_loss], metrics=[dice_mc_metric])

    """"Обучаем нейросеть"""

    history_dice = unet_like.fit(train_dataset, validation_data=test_dataset, epochs=5, initial_epoch=0)

    # Создаем папку для сохранения
    save_dir = 'C:/Users/Admin/Documents/CVtr/saved_models'
    os.makedirs(save_dir, exist_ok=True)

    # 1. Сохраняем в формате Keras (.keras)
    keras_path = os.path.join(save_dir, 'unet_model.keras')
    unet_like.save(keras_path)
    print(f"Модель сохранена в Keras формате: {keras_path}")

    # 2. Сохраняем веса отдельно (.h5)
    #weights_path = os.path.join(save_dir, 'unet_weights.h5')
    #unet_like.save_weights(weights_path)
    #print(f"Веса модели сохранены: {weights_path}")

    # 3. Сохраняем архитектуру модели
    #model_json = unet_like.to_json()
    #with open(json_path, 'w') as json_file:
    #    json_file.write(model_json)
    #print(f"Архитектура модели сохранена: {json_path}")

    # 4. Экспортируем в SavedModel формат (для использования с TFLite/TFServing)
    export_dir = os.path.join(save_dir, 'saved_model')
    unet_like.export(export_dir)
    print(f"Модель экспортирована в SavedModel: {export_dir}")



if __name__ == "__main__":
    #main()

    model_path = 'C:/Users/Admin/Documents/CVtr/saved_models/unet_model.keras'
    try:
        trained_model = tf.keras.models.load_model(
            model_path,
            custom_objects={
                'dice_mc_metric': dice_mc_metric,
                'dice_mc_loss': dice_mc_loss,
                'dice_bce_mc_loss': dice_bce_mc_loss
            }
        )
        print("✓ Модель успешно загружена для тестирования")

        # Меню выбора режима
        print("\n=== ТЕСТИРОВАНИЕ МОДЕЛИ ===")
        print("1. Обработать видеофайл")
        print("2. Протестировать на изображении")
        print("3. Режим реального времени (веб-камера)")
        print("4. Выход")

        choice = input("\nВыберите режим (1-4): ").strip()

        if choice == '1':
            # Обработка видео
            video_path = input("Введите путь к видеофайлу: ").strip()
            output_path = input("Введите путь для сохранения результата: ").strip()

            if not output_path:
                output_path = 'segmented_video.mp4'

            frame_skip = input("Обрабатывать каждый N-й кадр (по умолчанию 1): ").strip()
            frame_skip = int(frame_skip) if frame_skip else 1

            process_video_with_model(trained_model, video_path, output_path, frame_skip)

        elif choice == '2':
            # Тестирование на изображении
            image_path = input("Введите путь к изображению: ").strip()

            if image_path:
                save_path = input("Введите путь для сохранения результата (опционально): ").strip()
                test_on_image(trained_model, image_path, save_path if save_path else None)

        elif choice == '3':
            # Режим реального времени
            camera_id = input("Введите ID камеры (по умолчанию 0): ").strip()
            camera_id = int(camera_id) if camera_id else 0

            real_time_segmentation(trained_model, camera_id)

        else:
            print("Выход из программы")

    except Exception as e:
        print(f"Ошибка при загрузке модели: {e}")
        print("Проверьте путь к файлу модели")
