Example implementation of HyperGraphX where we integrate some of the GNN operations into hyperdimensional grpah learning. This is based on the deep graph learning library (DGL).  Note that the aggregation and reduction can be further optimized. 

Compared with all other GNN implemenations, there is only one hyperparameter to tune: alpha. No need to tune for learning rate, batch size, weigh decay, number of attention heads, number of layers, etc. 

Some results:
Cora Citeseer Pubmed Chameleon Cornell Texas Wisconsin
GCN 0.815 0.711 0.790 0.598 0.367 0.408 0.456
GAT 0.83 0.725 0.79 0.429 0.543 0.583 0.494
HyperGraphX 0.783 0.690 0.750 0.70 0.75 0.72 0.84

For the Heterophilous grphs, Chameleon Cornell Texas Wisconsin, the results for HyperGraphX are averaged over 10 different standard splits. For GAT, the numbers are taken from the original published paper and GCNII paper. 
