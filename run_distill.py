import torch
import json
import numpy as np
from torch import nn
import torch.nn.functional as F
import time
torch.set_printoptions(threshold=float('inf'), edgeitems=float('inf'))

class RelationDistillationLoss(nn.Module):
    def __init__(self, json_path, embedding_dim=768, delta=1.0):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.delta = delta
        self.teacher_embeddings = self._load_teacher_embeddings(json_path)
        
    def _load_teacher_embeddings(self, json_path):
        try:
            with open(json_path, 'r') as f:
                embeds = json.load(f)
            teacher_embeddings = {}
            for func_name, embedding_data in embeds.items():
                embedding = np.array(embedding_data[0][1][0], dtype=np.float32)
                teacher_embeddings[func_name.lower()] = torch.from_numpy(embedding)
            return teacher_embeddings
        except Exception as e:
            print(f"Error loading teacher embeddings: {e}")
            return {}
    
    def get_teacher_embedding(self, func_names,device):
        if isinstance(func_names, torch.Tensor):
            func_names = [name.item() for name in func_names]
        def _lookup_embedding(name):
            try:
                name_lower = name.lower() 
                emb = self.teacher_embeddings.get(name_lower, None)
            except Exception as e:
                emb = None
            if emb is None:
                return torch.zeros(self.embedding_dim, dtype=torch.float32)
            return emb.clone() 
        batch_emb = torch.stack([_lookup_embedding(name) for name in func_names])
        return batch_emb.to(device)
    

    def huber_loss(self, x, y):
        error = x - y
        abs_error = torch.abs(error)
        quadratic_loss = 0.5 * torch.square(error)
        linear_loss = self.delta * abs_error - 0.5 * self.delta ** 2
        return torch.where(abs_error <= self.delta, quadratic_loss, linear_loss)

    def compute_embedding_similarity_matrix(self, positive_emb1, positive_emb2):
        normalized_emb1 = F.normalize(positive_emb1, p=2, dim=1)  
        normalized_emb2 = F.normalize(positive_emb2, p=2, dim=1)  
        cosine_matrix = torch.matmul(normalized_emb1, normalized_emb2.t())      
        return cosine_matrix      
    
    def get_last_part(self, name):
        if isinstance(name, torch.Tensor):
            if name.dtype == torch.uint8:
                name_str = name.numpy().tobytes().decode('utf-8', errors='ignore').strip()
            else:
                name_str = str(name.item())
        else:
            name_str = str(name)
        parts = name_str.split('/')
        return parts[-1] if parts else '' 

    def create_positive_pair_matrix(self, names1, names2):
        last_parts1 = [self.get_last_part(x) for x in names1]
        last_parts2 = [self.get_last_part(x) for x in names2]
        idx_map = {name: i for i, name in enumerate(set(last_parts1 + last_parts2))}
        t1 = torch.tensor([idx_map[x] for x in last_parts1])
        t2 = torch.tensor([idx_map[x] for x in last_parts2])
        equal_matrix = (t1[:, None] == t2[None, :]).float()
        return equal_matrix
    
    def process_similarity_matrices(self, scaled_student, scaled_teacher, positive_matrix):
        scaled_pos_s = scaled_student * positive_matrix
        scaled_pos_t = scaled_teacher * positive_matrix
        diag_square = self.huber_loss(scaled_pos_s, scaled_pos_t)
        row_loss_sum = torch.sum(diag_square, dim=1) 
        row_positive_count = torch.sum(positive_matrix, dim=1)
        safe_row_count = torch.max(row_positive_count, torch.tensor(1.0, device=row_positive_count.device))
        row_means_positive = row_loss_sum / safe_row_count  
        def get_positive_ranks_average(matrix):
            n = matrix.shape[0]
            row_length = matrix.shape[1]  
            first_elements = matrix[:, :1]  
            all_equal = torch.all(matrix == first_elements, dim=1) 
            all_equal_mask = all_equal.unsqueeze(1).repeat(1, row_length) 
            sorted_indices = torch.argsort(matrix, dim=1, descending=True) 
            original_ranks = torch.argsort(sorted_indices, dim=1) + 1 
            ranks = torch.where(
                all_equal_mask,
                torch.full_like(original_ranks, row_length),
                original_ranks
            )
            positive_mask = positive_matrix.to(dtype=ranks.dtype)
            positive_ranks = ranks*positive_mask  
            mranks = 1/ranks
            positive_ranks_float = positive_ranks.to(dtype=torch.float32)
            reciprocal_ranks = torch.where(
                positive_ranks_float > 0,
                1/positive_ranks_float,
                torch.zeros_like(positive_ranks_float)
            )
            positive_counts = torch.sum(positive_mask, dim=1).to(dtype=torch.float32)
            positive_counts = torch.max(positive_counts, torch.tensor(1.0, device=positive_counts.device))     
            avg_reciprocal = torch.sum(reciprocal_ranks, dim=1) / positive_counts
            return avg_reciprocal,mranks
        
        student_diag_ranks,mranks1 = get_positive_ranks_average(scaled_student)
        teacher_diag_ranks,mranks2 = get_positive_ranks_average(scaled_teacher)
        negative_mask = (positive_matrix == 0.0)
        student_neg_mranks = torch.where(
            negative_mask,
            mranks1,
            torch.full_like(scaled_student, -1e9) 
        )
        teacher_neg_mranks = torch.where(
            negative_mask,
            mranks2,
            torch.full_like(scaled_student, -1e9)
        )
        weights = abs(teacher_neg_mranks - student_neg_mranks)
        weights = weights / (weights.sum(dim=1, keepdim=True) + 1e-8)
        neg_loss_matrix = self.huber_loss(scaled_student, scaled_teacher) 
        neg_loss = torch.sum(neg_loss_matrix * weights, dim=1)  
        loss_all = 1 * row_means_positive + neg_loss
        rank_diff = teacher_diag_ranks - student_diag_ranks
        return loss_all, rank_diff

    def __call__(self, student_emb1, student_emb2, teacher_name1, teacher_name2):
        device1 = student_emb1.device  
        device2 = student_emb2.device  
        teacher_emb1 = self.get_teacher_embedding(teacher_name1,device1)
        teacher_emb2 = self.get_teacher_embedding(teacher_name2,device2) 
        positive_matrix = self.create_positive_pair_matrix(teacher_name1, teacher_name2)
        positive_matrix = positive_matrix.to(device1)
        teacher_matrix = self.compute_embedding_similarity_matrix(teacher_emb1, teacher_emb2)
        student_matrix = self.compute_embedding_similarity_matrix(student_emb1, student_emb2)        
        student_mean = torch.mean(student_matrix)
        student_std = torch.std(student_matrix)
        teacher_mean = torch.mean(teacher_matrix)
        teacher_std = torch.std(teacher_matrix)              
        student_matrix_norm = (student_matrix - student_mean) / (student_std + 1e-8)
        teacher_matrix_norm = (teacher_matrix - teacher_mean) / (teacher_std + 1e-8)

        #student_matrix_norm = (student_matrix + 1) \
        #              / (student_matrix.mean(dim=1, keepdim=True) + 1+ 1e-8)
        #teacher_matrix_norm = (teacher_matrix + 1) \
        #             / (teacher_matrix.mean(dim=1, keepdim=True) + 1+1e-8)

        loss_all, rank_diff = self.process_similarity_matrices(
            student_matrix_norm, 
            teacher_matrix_norm,
            positive_matrix,
        )       
        weight_mask = torch.where(
            rank_diff > 0, 
            torch.ones_like(rank_diff, dtype=torch.float32), 
            torch.zeros_like(rank_diff, dtype=torch.float32) 
        )
        loss = torch.mean(loss_all*weight_mask)

        return Lambda*loss
