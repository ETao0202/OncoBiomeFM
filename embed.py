"""Export 128 specimen embedding and 64 shared-genus embedding coordinates."""
from inference import run
from score import arguments

if __name__ == "__main__":
    a=arguments(__doc__)
    from entrypoints import embeddings
    emb=embeddings(a)
    emb.to_csv(a.out,sep="\t",na_rep="NA")
