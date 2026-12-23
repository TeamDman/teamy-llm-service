//! A scrollback-preserving line prompt. All terminal writes belong to this task.
use super::{
    conversation::Conversation,
    decision_config,
    engine::InteractiveEngine,
    prompt_request,
    protocol::{WorkerAction, WorkerEvent},
    terminal_output::{TerminalLease, sanitize_for_terminal_display},
};
use crate::cli::interactive::InteractiveCli;
use crossterm::{
    cursor::MoveToColumn,
    event::{
        DisableBracketedPaste, EnableBracketedPaste, Event, EventStream, KeyCode, KeyEventKind,
        KeyModifiers,
    },
    execute,
    terminal::{Clear, ClearType, disable_raw_mode, enable_raw_mode},
};
use eyre::{Result, bail, ensure};
use futures_util::{FutureExt, StreamExt};
use std::{
    io::{self, IsTerminal, Write},
    panic::AssertUnwindSafe,
    time::Duration,
};
use teamy_cancellation::CancellationToken;
use teamy_llm_service::TeamyLlmService;
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};
const MAX_INPUT: usize = 256 * 1024;
const HELP: &str = "Enter sends; Alt+Enter or trailing \\ continues; Use triple double-quotes on opening/closing lines for multiline blocks; bracketed paste stays in one turn when supported. /clear resets chat; /decide and /chat switch modes; /exit quits. Ctrl+C/Esc cancels work or exits when idle; Ctrl+Q exits. Left/Right/Home/End edit; Ctrl+U clears input.";

pub(super) async fn run_repl(
    args: InteractiveCli,
    service: TeamyLlmService,
    cancellation: CancellationToken,
    model: Option<String>,
) -> Result<()> {
    ensure!(
        io::stdin().is_terminal() && io::stderr().is_terminal(),
        "interactive requires terminal stdin and stderr; use --script otherwise"
    );
    let mut owner = Owner::enter()?;
    let mut engine =
        match InteractiveEngine::spawn(cancellation.clone(), args.execution.endpoint()?).await {
            Ok(engine) => engine,
            Err(error) => {
                owner.restore()?;
                return Err(error);
            }
        };
    let outcome = AssertUnwindSafe(run_loop(
        &args,
        &service,
        &cancellation,
        &mut engine,
        &mut owner,
        model,
    ))
    .catch_unwind()
    .await;
    let result = outcome.unwrap_or_else(|_| Err(eyre::eyre!("interactive session panicked")));
    let shutdown = engine.shutdown().await;
    let restoration = owner.restore();
    let mut errors = Vec::new();
    for result in [result, shutdown, restoration] {
        if let Err(e) = result {
            errors.push(format!("{e:#}"));
        }
    }
    if !errors.is_empty() {
        bail!("{}", errors.join("; "));
    }
    Ok(())
}
struct Owner {
    lease: Option<TerminalLease>,
    raw: bool,
    paste: bool,
}
impl Owner {
    fn enter() -> Result<Self> {
        let mut owner = Self {
            lease: Some(TerminalLease::acquire()?),
            raw: true,
            paste: false,
        };
        enable_raw_mode()?;
        owner.paste = true;
        execute!(io::stderr(), EnableBracketedPaste)?;
        Ok(owner)
    }
    fn write(&self, text: &str) -> Result<()> {
        let mut out = io::stderr().lock();
        out.write_all(text.replace('\n', "\r\n").as_bytes())?;
        out.flush()?;
        Ok(())
    }
    fn clear_line(&self) -> Result<()> {
        execute!(io::stderr(), MoveToColumn(0), Clear(ClearType::CurrentLine))?;
        Ok(())
    }
    fn logs(&self, editing: bool, partial_response: &mut bool) -> Result<bool> {
        let logs = self.lease.as_ref().expect("active lease").take_logs()?;
        if logs.records.is_empty() && logs.dropped == 0 {
            return Ok(false);
        }
        if editing {
            self.clear_line()?;
        }
        if *partial_response {
            self.write("\n")?;
            *partial_response = false;
        }
        for record in logs.records {
            self.write(&safe_log(&record))?;
        }
        if logs.dropped > 0 {
            self.write(&format!("[{} human log records dropped]\n", logs.dropped))?;
        }
        Ok(true)
    }
    fn restore(&mut self) -> Result<()> {
        if self.lease.is_none() {
            return Ok(());
        }
        let mut failures = Vec::new();
        let mut partial = false;
        if let Err(e) = self.logs(false, &mut partial) {
            failures.push(format!("drain logs: {e}"));
        }
        if self.paste {
            match execute!(io::stderr(), DisableBracketedPaste) {
                Ok(()) => self.paste = false,
                Err(e) => failures.push(format!("restore paste: {e}")),
            }
        }
        if self.raw {
            match disable_raw_mode() {
                Ok(()) => self.raw = false,
                Err(e) => failures.push(format!("restore terminal: {e}")),
            }
        }
        if !self.raw
            && !self.paste
            && let Err(e) = self.lease.take().expect("lease").release()
        {
            failures.push(format!("release output: {e}"));
        }
        if !failures.is_empty() {
            bail!("{}", failures.join("; "));
        }
        Ok(())
    }
}
impl Drop for Owner {
    fn drop(&mut self) {
        let _ = self.restore();
    }
}
fn safe_log(text: &str) -> String {
    // Formatter SGR can be discarded without passing native control sequences.
    let mut plain = String::new();
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\u{1b}' && chars.peek() == Some(&'[') {
            let mut probe = chars.clone();
            probe.next();
            while probe
                .peek()
                .is_some_and(|c| c.is_ascii_digit() || *c == ';')
            {
                probe.next();
            }
            if probe.next() == Some('m') {
                chars = probe;
                continue;
            }
        }
        plain.push(c);
    }
    sanitize_for_terminal_display(&plain.replace("\r\n", "\n"))
}
#[derive(Default)]
struct Input {
    text: String,
    cursor: usize,
}
impl Input {
    fn insert(&mut self, text: &str) -> Result<()> {
        let text = text.replace("\r\n", "\n").replace('\r', "\n");
        ensure!(
            self.text.len() + text.len() <= MAX_INPUT,
            "Input exceeds 256 KiB; Ctrl+U clears it"
        );
        self.text.insert_str(self.cursor, &text);
        self.cursor += text.len();
        Ok(())
    }
    fn left(&mut self) {
        if let Some((i, _)) = self.text[..self.cursor].char_indices().next_back() {
            self.cursor = i;
        }
    }
    fn right(&mut self) {
        if let Some(c) = self.text[self.cursor..].chars().next() {
            self.cursor += c.len_utf8();
        }
    }
    fn backspace(&mut self) {
        let end = self.cursor;
        self.left();
        self.text.drain(self.cursor..end);
    }
    fn delete(&mut self) {
        if let Some(c) = self.text[self.cursor..].chars().next() {
            self.text.drain(self.cursor..self.cursor + c.len_utf8());
        }
    }
    fn continue_input(&mut self, multiline: &mut bool) -> Result<bool> {
        const DELIMITER: &str = "\"\"\"";
        if *multiline {
            if self.text.rsplit('\n').next().unwrap_or("").trim() == DELIMITER {
                let end = self.text.rfind('\n').unwrap_or(0);
                self.text.truncate(end);
                self.cursor = self.text.len();
                *multiline = false;
                return Ok(false);
            }
            self.insert("\n")?;
            return Ok(true);
        }
        if self.text.trim() == DELIMITER {
            self.text.clear();
            self.cursor = 0;
            *multiline = true;
            return Ok(true);
        }
        if self.text.ends_with('\\') {
            self.text.pop();
            self.cursor = self.text.len();
            self.insert("\n")?;
            return Ok(true);
        }
        Ok(false)
    }
    fn render(&self, owner: &Owner, decide: bool, multiline: bool) -> Result<()> {
        owner.clear_line()?;
        let width = crossterm::terminal::size()?.0.saturating_sub(1).max(1) as usize;
        let requested_prefix = if multiline {
            "... "
        } else if decide {
            "decide >>> "
        } else {
            ">>> "
        };
        let prefix = &requested_prefix[..requested_prefix.len().min(width)];
        // Show a horizontal window of the draft, with newlines represented visibly.
        let before = display_input(&self.text[..self.cursor]);
        let after = display_input(&self.text[self.cursor..]);
        let room = width.saturating_sub(prefix.len());
        let mut start = before.len();
        let mut used = 0;
        for (index, c) in before.char_indices().rev() {
            let cells = c.width().unwrap_or(0);
            if used + cells > room {
                break;
            }
            start = index;
            used += cells;
        }
        let tail = &before[start..];
        let col = prefix.len() + tail.width();
        let mut suffix = String::new();
        for c in after.chars() {
            let mut next = suffix.clone();
            next.push(c);
            if next.width() + col > width {
                break;
            }
            suffix = next;
        }
        owner.write(&format!("{prefix}{tail}{suffix}"))?;
        execute!(io::stderr(), MoveToColumn(col as u16))?;
        Ok(())
    }
}
fn display_input(text: &str) -> String {
    sanitize_for_terminal_display(text)
        .replace('\n', " ↵ ")
        .replace('\t', "    ")
}
struct Active {
    id: u64,
    user: String,
    decide: bool,
    cancelled: bool,
}
async fn run_loop(
    args: &InteractiveCli,
    service: &TeamyLlmService,
    cancellation: &CancellationToken,
    engine: &mut InteractiveEngine,
    owner: &mut Owner,
    model: Option<String>,
) -> Result<()> {
    owner.write(&format!(
        "teamy-llm — {}\n{HELP}\n",
        sanitize_for_terminal_display(
            model
                .as_deref()
                .or(args.selection.model.as_deref())
                .unwrap_or("selected model")
        )
    ))?;
    let mut input = Input::default();
    let mut history = Conversation::default();
    let mut decide = false;
    let mut multiline = false;
    let mut active: Option<Active> = None;
    let mut partial = false;

    let mut events = EventStream::new();
    let mut ticks = tokio::time::interval(Duration::from_millis(50));
    input.render(owner, decide, multiline)?;
    loop {
        if cancellation.is_cancelled() {
            if let Some(job) = &active {
                engine.cancel(job.id).await?;
            }
            crate::bail_if_cancelled(cancellation)?;
        }
        tokio::select! {
            _ = ticks.tick() => { if owner.logs(active.is_none(), &mut partial)? && active.is_none() { input.render(owner, decide, multiline)?; } }
            reply = engine.next_event(), if active.is_some() => {
                let reply = reply?;
                owner.logs(false, &mut partial)?;
                match reply.event {
                    WorkerEvent::Token { text } => { owner.write(&sanitize_for_terminal_display(&text))?; partial = !text.ends_with('\n'); }
                    WorkerEvent::Completed { result_json, .. } => {
                        let job = active.take().expect("active turn");
                        if partial { owner.write("\n")?; partial = false; }
                        if job.decide { owner.write(&format!("{}\n", sanitize_for_terminal_display(&result_json)))?; }
                        else { history.complete(job.user, &result_json, job.cancelled, args.thinking)?; }
                        if job.cancelled { owner.write("[cancelled turn omitted from conversation]\n")?; }
                        input.render(owner, decide, multiline)?;
                    }
                    WorkerEvent::Failed { message, .. } => {
                        active = None;
                        if partial { owner.write("\n")?; partial = false; }
                        owner.write(&format!("[{}]\n", sanitize_for_terminal_display(&message)))?;
                        input.render(owner, decide, multiline)?;
                    }
                    _ => {}
                }
            }
            event = events.next() => {
                let Some(event) = event else { bail!("terminal event stream ended"); };
                match event? {
                    Event::Key(key) if matches!(key.kind, KeyEventKind::Press | KeyEventKind::Repeat) => {
                        let control = key.modifiers.contains(KeyModifiers::CONTROL);
                        let exit = control && matches!(key.code, KeyCode::Char('q') | KeyCode::Char('d'));
                        let cancel = key.code == KeyCode::Esc || (control && key.code == KeyCode::Char('c'));
                        if exit || cancel {
                            if let Some(job) = &mut active {
                                if !job.cancelled {
                                    engine.cancel(job.id).await?;
                                    job.cancelled = true;
                                }
                                if exit {
                                    owner.write("\n")?;
                                    return Ok(());
                                }
                            } else {
                                owner.clear_line()?;
                                owner.write("\n")?;
                                return Ok(());
                            }
                            continue;
                        }
                        if active.is_some() { continue; }
                        match key.code {
                            KeyCode::Enter if key.modifiers.intersects(KeyModifiers::ALT | KeyModifiers::SHIFT) => { input.insert("\n")?; }
                            KeyCode::Enter => {
                                let continuation = match input.continue_input(&mut multiline) {
                                    Ok(continuation) => continuation,
                                    Err(e) => { owner.clear_line()?; owner.write(&format!("[{e}]\n"))?; true }
                                };
                                if !continuation && !input.text.trim().is_empty() {
                                    owner.clear_line()?; owner.write(&format!(">>> {}\n", sanitize_for_terminal_display(&input.text)))?;
                                    let text = std::mem::take(&mut input.text); input.cursor = 0;
                                    match text.trim() {
                                        "/exit" | "/quit" => return Ok(()),
                                        "/clear" | "/reset" => { history.clear(); owner.write("Conversation cleared; resident model retained.\n")?; }
                                        "/help" => owner.write(&format!("{HELP}\n"))?,
                                        "/chat" => decide = false,
                                        "/decide" => { if decision_config(args).is_ok() { decide = true; } else { owner.write("Configure a decision provider before /decide.\n")?; } }
                                        _ => {
                                            let command = if decide { decision_config(args).map(|config| WorkerAction::Decide { config, request_json: text.clone() }) }
                                                else { prompt_request(args, service, text.clone()).and_then(|r| history.prepare(r)).map(|request| WorkerAction::Prompt { request }) };
                                            match command {
                                                Ok(command) => { let id = engine.submit(command).await?; active = Some(Active { id, user: text, decide, cancelled: false }); }
                                                Err(e) => owner.write(&format!("[{}]\n", sanitize_for_terminal_display(&e.to_string())))?,
                                            }
                                        }
                                    }
                                }
                            }
                            KeyCode::Left => input.left(), KeyCode::Right => input.right(),
                            KeyCode::Home => input.cursor = 0, KeyCode::End => input.cursor = input.text.len(),
                            KeyCode::Backspace => input.backspace(), KeyCode::Delete => input.delete(),
                            KeyCode::Char('u') if control => { input = Input::default(); multiline = false; },
                            KeyCode::Char(c) if !control && !key.modifiers.contains(KeyModifiers::ALT) => { if let Err(e) = input.insert(&c.to_string()) { owner.clear_line()?; owner.write(&format!("[{e}]\n"))?; } }
                            _ => {}
                        }
                        if active.is_none() { input.render(owner, decide, multiline)?; }
                    }
                    Event::Paste(text) if active.is_none() => { if let Err(e) = input.insert(&text) { owner.clear_line()?; owner.write(&format!("[{e}]\n"))?; } input.render(owner, decide, multiline)?; }
                    Event::Resize(_, _) if active.is_none() => input.render(owner, decide, multiline)?,
                    _ => {}
                }
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn multiline_paste_and_unicode_editing_are_atomic_and_bounded() {
        let mut input = Input::default();
        input.insert("café\r\n日本語").unwrap();
        input.left();
        input.backspace();
        assert_eq!(input.text, "café\n日語");
        input.insert("本").unwrap();
        assert_eq!(input.text, "café\n日本語");
        let original = input.text.clone();
        assert!(input.insert(&"x".repeat(MAX_INPUT)).is_err());
        assert_eq!(input.text, original);
    }
    #[test]
    fn windows_key_event_multiline_block_waits_for_the_closing_delimiter() {
        let mut input = Input::default();
        let mut multiline = false;
        input.insert("\"\"\"").unwrap();
        assert!(input.continue_input(&mut multiline).unwrap());
        assert!(multiline);
        input.insert("café").unwrap();
        assert!(input.continue_input(&mut multiline).unwrap());
        input.insert("日本語").unwrap();
        assert!(input.continue_input(&mut multiline).unwrap());
        assert_eq!(input.text, "café\n日本語\n");
        input.insert("\"\"\"").unwrap();
        assert!(!input.continue_input(&mut multiline).unwrap());
        assert!(!multiline);
        assert_eq!(input.text, "café\n日本語");
    }
    #[test]
    fn log_controls_cannot_clear_scrollback() {
        assert_eq!(safe_log("\x1b[31mWARN\x1b[0m\r\n"), "WARN\n");
        assert_eq!(safe_log("\x1b[2J"), "\\x1b[2J");
    }
}
