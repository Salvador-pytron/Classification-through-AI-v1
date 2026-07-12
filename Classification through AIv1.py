import tensorflow as tf
import numpy as np
import pandas as pd

#Признаки Имя возратс средний чек частота посещение (раз в неделю)
dataset = np.array([
    ['Володя', 20, 499, 3, 1],
    ['Вера', 30, 799, 2, 0],
    ['Ангелина', 17, 350, 7, 1],
    ['Виктор', 25, 699, 5, 0],
    ['Игорь', 19, 1000, 2, 1],
    ['Анна', 45, 1500, 1, 0],
    ['Дмитрий', 22, 600, 4, 1],
    ['Ольга', 35, 1200, 3, 1],
    ['Максим', 28, 850, 2, 0],
    ['Елена', 50, 2100, 1, 0],
    ['Артем', 21, 450, 6, 1],
    ['Мария', 26, 700, 3, 1],
    ['Иван', 33, 1100, 2, 0],
    ['София', 19, 300, 5, 1],
    ['Павел', 41, 1800, 1, 0],
    ['Татьяна', 29, 950, 4, 1],
    ['Алексей', 24, 550, 3, 1],
    ['Наталья', 38, 1350, 2, 0],
    ['Никита', 23, 750, 5, 1],
    ['Екатерина', 31, 900, 3, 1],
    ['Михаил', 47, 2300, 1, 0],
    ['Юлия', 20, 400, 4, 1],
    ['Сергей', 36, 1600, 2, 0],
    ['Дарья', 27, 800, 3, 1],
    ['Андрей', 55, 2500, 1, 0],
    ['Кристина', 18, 350, 6, 1],
    ['Роман', 32, 1050, 2, 0],
    ['Алина', 25, 650, 4, 1],
    ['Владимир', 42, 1950, 1, 0],
    ['Валерия', 22, 500, 5, 1]
])

X = np.delete(dataset, 0, axis=1) #удаляем 1 столбец

X = np.delete(X, 3, axis=1) #удаляем 3 столбец

X = X.astype(np.float32)

#Вернется или нет
y = np.array([1, 0, 1, 0, 1, 0, 1, 1, 0, 0,1, 1, 0, 1, 0, 1, 1, 0, 1, 1,0, 1, 0, 1, 0,1, 0, 1, 0, 1], dtype=np.float32)

norm_layer = tf.keras.layers.Normalization(axis=-1)
norm_layer.adapt(X)

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(3,)),
    norm_layer,
    tf.keras.layers.Dense(512, activation='relu'),
    tf.keras.layers.Dense(16, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid'),
])

model.compile(
    optimizer = 'adam',
    loss = 'binary_crossentropy',
    metrics = ['accuracy']
)
model.fit(X,y,epochs = 20)

X_train = np.array([
    [24, 599, 4]
])


predict = model.predict(X_train)
print(predict)
if np.round(predict) != 0 :
    print('Да вернется')
