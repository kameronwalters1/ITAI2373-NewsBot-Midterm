from src.analysis.topic_modeler import TopicModeler

def test_nmf_assigns_each_document():
    model=TopicModeler(2,"nmf"); model.fit_transform(["solar energy battery grid","solar panels renewable power","bank loan credit market","bank invests in local business"])
    assert len(model.labels()) == 4
