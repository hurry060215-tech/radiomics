use ov_radiomics_core::learning::{compare_protocols, FeatureTableManifest, InputProtocol};
use serde_json::json;

#[test]
fn native_protocol_compares_only_parameters_used_by_the_feature_family() {
    let names = [
        "original_shape_MeshVolume",
        "original_firstorder_TotalEnergy",
        "original_glcm_Contrast",
    ];
    let make = |width: u32, shift: u32| {
        let manifest:FeatureTableManifest=serde_json::from_value(json!({
            "format":"radiomics.feature-table","schema_version":1,"samples":[],
            "features":names.iter().map(|s|json!({"name":s,"definition":"test","unit":"arbitrary"})).collect::<Vec<_>>(),
            "effective_parameters":{"workflow":{"preparation":[],"extraction":{
                "discretization":{"method":"fixed_width","width":width},"voxel_array_shift":shift,"aggregation":"direction_mean"}}},
            "quality":[],"csv_null_value":null,"table_sha256":null
        })).unwrap();
        InputProtocol::from_feature_manifest(&manifest)
    };
    let a = make(5, 0);
    let b = make(7, 3);
    let report = compare_protocols(&names.map(String::from), Some(&a), Some(&b)).unwrap();
    let changed: Vec<_> = report
        .conflicts
        .iter()
        .map(|d| (d.feature.as_str(), d.field.as_str()))
        .collect();
    assert_eq!(
        changed,
        vec![(names[1], "calculation"), (names[2], "discretization")]
    );
}
