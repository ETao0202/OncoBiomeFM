"""Export fused or shared embeddings at the measured taxonomic resolution."""
from score import arguments

if __name__ == "__main__":
    a=arguments(__doc__)
    from oncobiome.entrypoints import embeddings
    emb=embeddings(a)
    emb.to_csv(a.out,sep="\t",na_rep="NA")
