"""Dispatch declared taxonomic resolution without imputing unobserved species."""
from oncobiome.genus_input import score_genera
from oncobiome.inference import run


def genus_only(a):
    if a.level=="species" and a.assay!="WGS":
        raise ValueError("Species input requires WGS. Use genus-level profiles for 16S or ITS.")
    return a.assay=="WGS" and a.level=="genus"


def scores(a):
    from score import score
    if a.task=="tumor-site":
        if genus_only(a) or a.source_assay is not None or a.space!="auto" or a.attributions is not None:
            raise ValueError("The tumor-site probe uses the same-assay native 128d representation.")
        from oncobiome.tumor_site import site_scores
        return site_scores(a.input,a.assay,a.release,a.orientation)
    if not genus_only(a):
        try:
            return score(a.input,a.assay,a.release,a.orientation,a.source_assay,a.space,a.attributions,a.top_k)
        except ValueError as e:
            if a.level!="auto" or a.assay!="WGS" or not str(e).startswith("No taxa matched"):
                raise
    return score_genera(a.input,a.release,a.orientation,a.source_assay,a.space,a.attributions,a.top_k)[0]


def embeddings(a):
    if not genus_only(a):
        try:
            return run(a.input,a.assay,a.release,a.orientation)[1]
        except ValueError as e:
            if a.level!="auto" or a.assay!="WGS" or not str(e).startswith("No taxa matched"):
                raise
    return score_genera(a.input,a.release,a.orientation)[1]
