"""E9 recurrent context classifier."""
import torch

def require(ok,message):
    if not ok: raise ValueError(message)

def model_from_base(w,b,hidden,device):
    class ContextHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer('base_w',w.clone().double());self.register_buffer('base_b',b.clone().double())
            self.project=torch.nn.Sequential(torch.nn.Linear(1024,256),torch.nn.LayerNorm(256),torch.nn.GELU(),torch.nn.Dropout(0.2))
            self.context=torch.nn.GRU(256,hidden,num_layers=2,batch_first=True,bidirectional=True,dropout=0.2)
            self.output=torch.nn.Linear(2*hidden,50)
            torch.nn.init.zeros_(self.output.weight);torch.nn.init.zeros_(self.output.bias)

        def forward(self,x,lengths):
            z=self.project(x.float()*32)
            packed=torch.nn.utils.rnn.pack_padded_sequence(z,lengths,batch_first=True,enforce_sorted=False)
            packed,_=self.context(packed)
            z,_=torch.nn.utils.rnn.pad_packed_sequence(packed,batch_first=True,total_length=x.shape[1])
            return x.double()@self.base_w+self.base_b+self.output(z).double()
    return ContextHead().to(device)

def optimizer_for(model):
    return torch.optim.AdamW([{'params':[p for p in model.parameters() if p.ndim>1],'weight_decay':0.001},{'params':[p for p in model.parameters() if p.ndim==1],'weight_decay':0.0}],lr=0.0003)

def loss_fn(scores,labels,weights,expected_words):
    return torch.nn.functional.cross_entropy(scores.reshape(-1,50),labels.reshape(-1),weight=weights,ignore_index=-100,reduction='sum')/(len(labels)*expected_words)

def evaluate(model,data):
    model.eval();parts=[]
    with torch.no_grad():
        for start in range(0,len(data['lengths']),16):
            lengths=data['lengths'][start:start+16]
            scores=model(data['x'][start:start+16],lengths)
            valid=torch.arange(scores.shape[1],device=scores.device)[None,:]<lengths.to(scores.device)[:,None]
            parts.append(scores[valid].cpu())
    return torch.cat(parts)
