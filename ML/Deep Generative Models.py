import numpy as np
real_data = np.array([40, 50, 60, 70, 80, 90])
def generator():
    return np.random.randint(30, 100)
def discriminator(mark):
    if mark in real_data:
        return "Real"
    else:
        return "Fake"
print("GAN - Student Marks Generation")
for i in range(5):
    fake_mark = generator()
result = discriminator(fake_mark)
print("Generated Mark:", fake_mark)
print("Discriminator:", result)
print()