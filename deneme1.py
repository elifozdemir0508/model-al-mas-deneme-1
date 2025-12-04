# Pytorh nedir: Derin öğrenme için kullanılan bir python kütüphanesidir. 
# temel özellikleri nelerdir: Tensor yapısı
#                             Otomatik türev
#                             Modüler yapı: torch.nn ile katmanlar, modeller oluşturabiliriz

"""
Torchvision nedir: Görüntü işleme:
                   Hazir veri setleri
                   Transformlsr: resim ölçeklendirme, normalize, augmentation
                   Hazir modeller
"""



import torch  # pythorc un ana modülü 
import torch.nn as nn # üstte bahsedildiği gibi katmnalar oluşuyor
from torch.utils.data import DataLoader # batch(eğitim sırasında verileri gruplar ve  öyle işler. Mesela  32 lik kullanırsak 32 den sonra loss hesaplanır, geri yayılım yapılır, ağırlıklar güncellenir. Sonra diğer gruba geçer ) , dataseti parçalar

from torchvision.datasets import ImageFolder # klasör yapısını datasete atar, otomatik okur ve yener
from torchvision import transforms # görüntü işleme kısmı. Normalize, RandomFlip gibi işlemler
from torchvision.models import efficientnet_b0

from sklearn.metrics import accuracy_score, classification_report


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device) # eğitim hangi cihazda yapılacak onu söylüyor. 

train_transform = transforms.Compose([
    transforms.Resize((224,224)), # görüntüler modele uygun boyut hale getiriliyor. 
    transforms.ToTensor(), # pytorch un okuyabileceği şekie getirmek
   
])

test_transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
   
])

train_data = ImageFolder("veri/train", transform=train_transform) #klasörden veriyi okuma, alt klasörü etiket olarak alır
test_data = ImageFolder("veri/test", transforms=test_transform)


train_loader = DataLoader(train_data, batch_size=16, shuffle=True) # üstte anlatmıştık. shuffle=karıştırarak okutmak için
test_loader = DataLoader(test_data, batch_size=16, shuffle=False)


model = efficientnet_b0(weights="IMAGENET_V1")

num_features = model.classifier[1].in_features # katmanın girdi boyutunu verir. bu değeri koruyup çıktı boyutunu ayarlar
num_classes = len(train_data.classes) # sınıf sayısına göre son katmanı değiştirir. 
model.classifier[1] = nn.Linear(num_features, num_classes)

model = model.to(device)

print(model.classifier) # çıktıyı yazdırmak
print("Sınıflar:", train_data.classes)


criterion = nn.CrossEntropyLoss() # sınıflandıma için kayyıp loss
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4) # ağırlıkları güncelleyen optimizer, lr öğrrnme oranı 

EPOCHS = 5

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad() # öncekilerden kalan gradientleri sıfırla
        outputs = model(images) # ileri yayılım
        loss = criterion(outputs, labels)
        loss.backward() # türev ilr parametrelerin gradientlerini hesaplar. 
        optimizer.step() # ağırlıkları güncelle

        running_loss += loss.item()

    avg_loss = running_loss / len(train_loader) # batch kayıplarının epoch sonu ortalaması 
    print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {avg_loss:.4f}")


model.eval()
all_preds = []
all_labels = []

with torch.no_grad(): # gradient hesaplamassı 
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        preds = torch.argmax(outputs, dim=1) # en büyük ortalamsı sınıf

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

acc = accuracy_score(all_labels, all_preds)
print("Test Accuracy:", acc)

print("\nClassification Report:\n")
print(classification_report(all_labels, all_preds, target_names=train_data.classes))

