import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
device = "cpu"
data = datasets.MNIST("./data", train=True, download=True,
transform=transforms.Compose([transforms.ToTensor(),
transforms.Normalize((0.5,), (0.5,))]))
loader = torch.utils.data.DataLoader(data, batch_size=64, shuffle=True)
G = nn.Sequential(nn.Linear(100,256), nn.ReLU(), nn.Linear(256,512),
nn.ReLU(), nn.Linear(512,784), nn.Tanh()).to(device)
D = nn.Sequential(nn.Linear(784,512), nn.LeakyReLU(0.2),
nn.Linear(512,256), nn.LeakyReLU(0.2),
nn.Linear(256,1), nn.Sigmoid()).to(device)
loss = nn.BCELoss()
go = torch.optim.Adam(G.parameters(), lr=0.0002)
do = torch.optim.Adam(D.parameters(), lr=0.0002)
for e in range(15):
  for real, _ in loader:
    real = real.view(-1,784).to(device)
n = len(real)
ones, zeros = torch.ones(n,1), torch.zeros(n,1)
fake = G(torch.randn(n,100))
do.zero_grad()
dl = loss(D(real),ones) + loss(D(fake.detach()),zeros)
dl.backward()
do.step()
go.zero_grad()
gl = loss(D(G(torch.randn(n,100))),ones)
gl.backward()
go.step()
print(f"Epoch {e+1}/15 completed")
with torch.no_grad():
  images = G(torch.randn(16,100)).view(-1,28,28)
fig, ax = plt.subplots(4,4,figsize=(6,6))
for a, img in zip(ax.flat,images):
  a.imshow(img,cmap="gray")
a.axis("off")
plt.show()