import torch
import numpy as np
import logging
from tqdm import tqdm
from torch.cuda.amp import autocast

logger = logging.getLogger(__name__)

def client_update_enhanced(client_id, model, global_model, optimizer, train_loader, 
                          epochs, device, mu, scaler, loss_function, grad_clip_norm,
                          early_stopping_patience=3):
    """
    Enhanced client update with gradient monitoring and FedProx support.
    """
    model.train()
    # If using FedProx (mu > 0), we need global params
    global_params = None
    if mu > 0:
        global_params = {name: param.clone() for name, param in global_model.named_parameters()}
    
    client_losses = []
    best_loss = float('inf')
    patience_counter = 0
    
    for epoch in range(epochs):
        epoch_loss = 0
        batch_count = 0
        grad_norms = []
        
        progress_bar = tqdm(train_loader, desc=f"Client {client_id} - Epoch {epoch+1}/{epochs}", 
                          unit="batch", leave=False)
        
        for batch_data in progress_bar:
            try:
                inputs, labels = batch_data["image"].to(device), batch_data["label"].to(device)
                
                # Handle batch_size=1
                if inputs.size(0) == 1:
                    model.eval() 
                else:
                    model.train()
                
                if torch.isnan(inputs).any() or torch.isnan(labels).any():
                    continue
                
                optimizer.zero_grad()
                
                with autocast():
                    outputs = model(inputs)
                    primary_loss = loss_function(outputs, labels)
                    
                    # FedProx regularization
                    total_loss = primary_loss
                    if mu > 0:
                        proximal_term = 0.0
                        for name, param in model.named_parameters():
                            if param.requires_grad:
                                proximal_term += torch.sum((param - global_params[name]) ** 2)
                        total_loss += (mu / 2) * proximal_term
                
                if torch.isnan(total_loss) or torch.isinf(total_loss):
                    continue
                
                scaler.scale(total_loss).backward()
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
                grad_norms.append(grad_norm.item())
                scaler.step(optimizer)
                scaler.update()
                
                epoch_loss += total_loss.item()
                batch_count += 1
                
                progress_bar.set_postfix({
                    "Loss": f"{total_loss.item():.4f}",
                    "GradNorm": f"{grad_norm:.3f}"
                })
                
            except RuntimeError as e:
                if "out of memory" in str(e):
                    torch.cuda.empty_cache()
                    continue
                elif "Expected more than 1 value per channel" in str(e):
                    continue
                else:
                    raise
        
        model.train()
        
        if batch_count > 0:
            avg_loss = epoch_loss / batch_count
            avg_grad_norm = np.mean(grad_norms) if grad_norms else 0
            client_losses.append(avg_loss)
            
            if avg_loss < best_loss:
                best_loss = avg_loss
                patience_counter = 0
            else:
                patience_counter += 1
            
            if avg_grad_norm < 0.01:
                break
            
            if patience_counter >= early_stopping_patience:
                break
    
    return model, client_losses
