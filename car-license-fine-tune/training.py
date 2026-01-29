import torch
import time


def train_and_evaluate_model(model, data_loader_train, data_loader_test,optimizer,lr_scheduler, num_epochs=25, device='cuda'):

    # 3. Early Stopping (Configuración manual)
    patience_early_stopping = 5
    best_val_loss = float('inf')
    epochs_no_improve = 0
    num_epochs = 20  # Máximo de épocas

    # --- Bucle de Entrenamiento ---
    for epoch in range(num_epochs):
        start_time = time.time()
        model.train() # Modo entrenamiento
        
        train_loss_accum = 0
        
        # --- TRAINING STEP ---
        for images, targets in data_loader_train:
            # Mover datos a GPU
            images = list(image.to(device) for image in images)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            # Forward pass (Devuelve el diccionario de 4 pérdidas)
            loss_dict = model(images, targets)
            
            # Sumar las 4 pérdidas para obtener el escalar final
            losses = sum(loss for loss in loss_dict.values())

            # Backpropagation
            optimizer.zero_grad()
            losses.backward()
            optimizer.step()
            
            train_loss_accum += losses.item()
        
        avg_train_loss = train_loss_accum / len(data_loader_train)

        # --- VALIDATION STEP (Para Early Stopping) ---
        # Truco: Usamos torch.no_grad() pero mantenemos model.train() 
        # para que el modelo siga devolviendo losses y no cajas.
        val_loss_accum = 0
        with torch.no_grad():
            for images, targets in data_loader_test:
                images = list(image.to(device) for image in images)
                targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
                
                loss_dict_val = model(images, targets)
                losses_val = sum(loss for loss in loss_dict_val.values())
                
                val_loss_accum += losses_val.item()
                
        avg_val_loss = val_loss_accum / len(data_loader_test)
        
        # --- Actualizar Scheduler y Early Stopping ---
        print(f"Epoch {epoch+1}/{num_epochs} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Time: {time.time() - start_time:.1f}s")
        
        # Paso del Scheduler
        lr_scheduler.step(avg_val_loss)

        # Lógica de Early Stopping
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            epochs_no_improve = 0
            torch.save(model.state_dict(), 'best_model.pth') # Guardar el mejor modelo
            print("  -> Modelo guardado (Mejora en validación)")
        else:
            epochs_no_improve += 1
            print(f"  -> Sin mejora por {epochs_no_improve} épocas")
            
        if epochs_no_improve >= patience_early_stopping:
            print("Early Stopping activado. Entrenamiento detenido.")
            break

    print("Fin del entrenamiento.")