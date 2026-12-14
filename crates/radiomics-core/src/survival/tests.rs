use super::*;

const TIME: [f64; 12] = [1., 2., 2., 3., 4., 4., 5., 6., 7., 7., 8., 9.];
const EVENT: [u8; 12] = [1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 0, 1];
const X: [f64; 12] = [2., 5., 1., 3., 6., 4., 2., 1., 4., 3., 5., 1.];
const Z: [u8; 12] = [0, 1, 1, 0, 1, 1, 1, 1, 0, 0, 0, 1];

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() < 1e-9,
        "actual {actual}, expected {expected}"
    );
}

#[test]
fn right_censoring_and_tied_event_counts() {
    let km = kaplan_meier(&[2., 1., 3., 2.], &[1, 0, 1, 0]).unwrap();
    assert_eq!(km.len(), 3);
    assert_eq!(km[0].survival, 1.);
    assert_eq!((km[1].at_risk, km[1].events, km[1].censored), (3, 1, 1));
    close(km[1].survival, 2. / 3.);
    assert_eq!(km[2].upper_95, 0.);
    // R survival 3.8.3 survdiff() and concordance(reverse=TRUE).
    close(
        logrank(&TIME, &EVENT, &Z).unwrap().chi_square.unwrap(),
        0.06235631014033874,
    );
    close(
        concordance_index(&TIME, &EVENT, &X)
            .unwrap()
            .c_index
            .unwrap(),
        0.5113636363636364,
    );
    assert_eq!(
        logrank(&TIME, &EVENT, &[1; 12]).unwrap().status,
        MetricStatus::OneGroup
    );
    assert_eq!(
        logrank(&TIME, &[0; 12], &Z).unwrap().status,
        MetricStatus::NoInformativeEvents
    );
    assert!(concordance_index(&TIME, &[0; 12], &X)
        .unwrap()
        .c_index
        .is_none());
}

#[test]
fn rank_tree_agrees_with_direct_comparisons() {
    let n = 140;
    let time: Vec<_> = (0..n).map(|i| ((i * 11) % 9) as f64).collect();
    let event: Vec<_> = (0..n).map(|i| u8::from(i % 3 != 0)).collect();
    let risk: Vec<_> = (0..n)
        .map(|i| (i % 5) as f64 + (i % 4) as f64 * 1e-8)
        .collect();
    let mut count = 0;
    let mut credit = 0.;
    for i in 0..n {
        for j in 0..n {
            if event[i] == 1 && (time[i] < time[j] || (time[i] == time[j] && event[j] == 0)) {
                count += 1;
                let delta = risk[i] - risk[j];
                if delta.abs() <= SCORE_TOLERANCE {
                    credit += 0.5;
                } else if delta > 0. {
                    credit += 1.;
                }
            }
        }
    }
    let result = concordance_index(&time, &event, &risk).unwrap();
    assert_eq!(result.comparable_pairs, count);
    close(result.c_index.unwrap(), credit / count as f64);
}

#[test]
fn reverse_km_is_trained_separately_and_unsupported_times_are_explicit() {
    let result = time_dependent_roc(
        &[1., 2., 2., 3., 4.],
        &[1, 1, 0, 1, 1],
        &[1., 2., 4., 2.],
        &[1, 1, 1, 0],
        &[1., 0., 0.5, 3.],
        2.,
    )
    .unwrap();
    // Event weights 1 and 1.5. Only the first case outranks the control.
    close(result.auc.unwrap(), 0.4);
    assert_eq!(
        (result.cases, result.controls, result.censored_by_horizon),
        (2, 1, 1)
    );
    assert_eq!(result.curve[0].threshold, None);
    assert_eq!(result.curve.len(), 4);
    for (horizon, status) in [
        (0.5, MetricStatus::NoCases),
        (3., MetricStatus::NoCensoringSupport),
        (4., MetricStatus::OutsideTrainingFollowup),
    ] {
        let result =
            time_dependent_roc(&[1., 3.], &[1, 0], &[1., 4.], &[1, 0], &[0., 1.], horizon).unwrap();
        assert_eq!(result.status, status);
        assert!(result.auc.is_none() && result.curve.is_empty());
    }
}

#[test]
fn cox_matches_r_breslow_and_reordered_predictions() {
    // R survival 3.8.3 coxph(Surv(time,event)~x+z,ties="breslow",nocenter=NULL).
    let values: Vec<_> = X.iter().zip(Z).map(|(&x, z)| vec![x, z as f64]).collect();
    let features = vec!["x".to_owned(), "z".to_owned()];
    let model = fit_cox(&TIME, &EVENT, &features, &values).unwrap();
    close(model.effects[0].coefficient, -0.04344150142484023);
    close(model.effects[1].coefficient, -0.2662100474867676);
    close(model.effects[0].standard_error, 0.2865667871213357);
    close(model.effects[1].lower_95, 0.1209034920394886);
    close(model.baseline[3].cumulative_hazard, 0.41072759958800376);
    close(model.risk_cutoff, -0.02041772515106932);
    let model_json = serde_json::to_string(&model).unwrap();
    let loaded: CoxModel = serde_json::from_str(&model_json).unwrap();
    let predicted = predict_cox(
        &loaded,
        &["z".into(), "x".into()],
        &[vec![0., 2.], vec![1., 5.]],
        &[1., 4., 7., 10.],
    )
    .unwrap();
    close(predicted[0].survival[0].unwrap(), 0.9038866375247473);
    close(predicted[0].survival[1].unwrap(), 0.6048078153052286);
    close(predicted[1].survival[2].unwrap(), 0.4183341087014646);
    assert!(predicted[0].survival[3].is_none());
    assert!(predict_cox(&model, &["x".into(), "y".into()], &values, &[1.]).is_err());
    assert!(fit_cox(&TIME, &EVENT, &features, &vec![vec![1., 2.]; 12]).is_err());
    assert!(fit_cox(&TIME, &[0; 12], &features, &values).is_err());
}

#[test]
fn malformed_inputs_stop_before_computation() {
    assert!(kaplan_meier(&[f64::NAN], &[1]).is_err());
    assert!(kaplan_meier(&[1.], &[2]).is_err());
    assert!(logrank(&[1.], &[1], &[2]).is_err());
    assert!(concordance_index(&TIME, &EVENT, &[0.]).is_err());
    assert!(time_dependent_roc(&TIME, &EVENT, &TIME, &EVENT, &X, 0.).is_err());
    assert!(serde_json::from_str::<SurvivalRequest>(
        r#"{"method":"kaplan_meier","time":[1],"event":[1],"unknown":2}"#
    )
    .is_err());
    let request = serde_json::from_str::<SurvivalRequest>(
        r#"{"method":"kaplan_meier","time":[1,2,3],"event":[1,0,1]}"#,
    )
    .unwrap();
    let response = serde_json::to_value(analyze(&request).unwrap()).unwrap();
    assert_eq!(response["method"], "kaplan_meier");
    assert_eq!(response["result"][0]["at_risk"], 3);
}
