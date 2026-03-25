import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from pathlib import Path
from urllib.request import urlretrieve

import torchvision
from torchvision import datasets, transforms

import matplotlib.pyplot as plt

# =========================
# Гиперпараметры
# =========================
n_epochs = 3
batch_size_train = 64
batch_size_test = 1000
learning_rate = 0.01
momentum = 0.5
log_interval = 10
random_seed = 1

torch.backends.cudnn.enabled = False
torch.manual_seed(random_seed)

# =========================
# Загрузка данных
# =========================
mnist_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])


def ensure_mnist_raw_files(data_root):
    raw_dir = Path(data_root) / "MNIST" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    base_url = "https://storage.googleapis.com/cvdf-datasets/mnist/"
    filenames = [
        "train-images-idx3-ubyte.gz",
        "train-labels-idx1-ubyte.gz",
        "t10k-images-idx3-ubyte.gz",
        "t10k-labels-idx1-ubyte.gz",
    ]

    for name in filenames:
        dst = raw_dir / name
        if not dst.exists():
            print(f"Скачиваю резервный файл: {name}")
            urlretrieve(base_url + name, dst.as_posix())


def load_mnist_dataset(train):
    data_root = "./data"
    try:
        return datasets.MNIST(
            data_root,
            train=train,
            download=True,
            transform=mnist_transform
        )
    except RuntimeError as exc:
        print("Стандартная загрузка MNIST не удалась, пробую резервное зеркало...")
        ensure_mnist_raw_files(data_root)
        return datasets.MNIST(
            data_root,
            train=train,
            download=False,
            transform=mnist_transform
        )


train_loader = torch.utils.data.DataLoader(
    load_mnist_dataset(train=True),
    batch_size=batch_size_train,
    shuffle=True
)

test_loader = torch.utils.data.DataLoader(
    load_mnist_dataset(train=False),
    batch_size=batch_size_test,
    shuffle=False
)

# =========================
# Просмотр данных
# =========================
examples = enumerate(test_loader)
batch_idx, (example_data, example_targets) = next(examples)

print("Размер данных:", example_data.shape)

fig = plt.figure()
for i in range(6):
    plt.subplot(2, 3, i + 1)
    plt.tight_layout()
    plt.imshow(example_data[i][0], cmap='gray', interpolation='none')
    plt.title(f"Ground Truth: {example_targets[i]}")
    plt.xticks([])
    plt.yticks([])
plt.show()

# =========================
# Модель (CNN)
# =========================
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        
        self.conv1 = nn.Conv2d(1, 10, kernel_size=5)
        self.conv2 = nn.Conv2d(10, 20, kernel_size=5)
        
        self.conv2_drop = nn.Dropout2d()
        
        self.fc1 = nn.Linear(320, 50)
        self.fc2 = nn.Linear(50, 10)

    def forward(self, x):
        x = F.relu(F.max_pool2d(self.conv1(x), 2))
        
        x = F.relu(
            F.max_pool2d(
                self.conv2_drop(self.conv2(x)), 2
            )
        )
        
        x = x.view(-1, 320)
        
        x = F.relu(self.fc1(x))
        
        x = F.dropout(x, training=self.training)
        
        x = self.fc2(x)
        
        return F.log_softmax(x, dim=1)

# =========================
# Инициализация
# =========================
network = Net()

optimizer = optim.SGD(
    network.parameters(),
    lr=learning_rate,
    momentum=momentum
)

# =========================
# Логирование
# =========================
train_losses = []
train_counter = []

test_losses = []
test_counter = [
    i * len(train_loader.dataset)
    for i in range(n_epochs + 1)
]

# =========================
# Train функция
# =========================
def train(epoch):
    network.train()
    
    for batch_idx, (data, target) in enumerate(train_loader):
        optimizer.zero_grad()
        
        output = network(data)
        
        loss = F.nll_loss(output, target)
        loss.backward()
        
        optimizer.step()
        
        if batch_idx % log_interval == 0:
            print(
                f'Train Epoch: {epoch} '
                f'[{batch_idx * len(data)}/{len(train_loader.dataset)} '
                f'({100. * batch_idx / len(train_loader):.0f}%)]\t'
                f'Loss: {loss.item():.6f}'
            )
            
            train_losses.append(loss.item())
            train_counter.append(
                (batch_idx * batch_size_train) + ((epoch - 1) * len(train_loader.dataset))
            )

# =========================
# Test функция
# =========================
def test():
    network.eval()
    
    test_loss = 0
    correct = 0
    
    with torch.no_grad():
        for data, target in test_loader:
            output = network(data)
            
            test_loss += F.nll_loss(
                output, target, reduction='sum'
            ).item()
            
            pred = output.data.max(1, keepdim=True)[1]
            
            correct += pred.eq(
                target.data.view_as(pred)
            ).sum().item()
    
    test_loss /= len(test_loader.dataset)
    test_losses.append(test_loss)
    
    print(
        f'\nTest set: Avg. loss: {test_loss:.4f}, '
        f'Accuracy: {correct}/{len(test_loader.dataset)} '
        f'({100. * correct / len(test_loader.dataset):.0f}%)\n'
    )

# =========================
# Запуск обучения
# =========================
test()

for epoch in range(1, n_epochs + 1):
    train(epoch)
    test()

# =========================
# График loss
# =========================
plt.figure()
plt.plot(train_counter, train_losses, color='blue')
plt.scatter(test_counter, test_losses, color='red')
plt.title('Training and Test Loss')
plt.xlabel('Number of training examples seen')
plt.ylabel('Loss')
plt.show()