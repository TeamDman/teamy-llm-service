use crate::cli::{
    decide::DecideCli, doctor::DoctorCli, interactive::InteractiveCli, model::ModelCli,
    prompt::PromptCli, serve::ServeCli, status::StatusCli, stop::StopCli, tokens::TokensCli,
    video::VideoCli,
};
use facet::Facet;
#[derive(Debug, Facet)]
#[repr(u8)]
pub enum Command {
    /// Query daemon identity, work queues, resident models and scoped memory observations.
    Status(StatusCli),
    /// Gracefully cancel/drain inference and stop the selected local daemon.
    Stop(StopCli),
    /// Check readiness without inference; optionally benchmark cold/resident generation.
    Doctor(DoctorCli),
    /// Serve local clients over Vox IPC.
    Serve(ServeCli),
    /// Inspect, prepare and select models.
    Model(ModelCli),
    /// Stream a generated answer from a local model.
    Prompt(PromptCli),
    /// Choose among versioned finite-choice options.
    Decide(DecideCli),
    /// Use resident models through an interactive terminal session.
    Interactive(InteractiveCli),
    /// Count tokens for text, a file, or stdin without loading model weights.
    Tokens(TokensCli),
    /// Observe a local clip or timestamped screenshots with the opt-in OneVision pilot.
    Video(VideoCli),
}
