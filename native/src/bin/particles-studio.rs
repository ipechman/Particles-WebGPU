#![cfg_attr(windows, windows_subsystem = "windows")]

fn main() {
    if let Err(err) = particles::run() {
        rfd::MessageDialog::new()
            .set_level(rfd::MessageLevel::Error)
            .set_title("Particles")
            .set_description(format!("{err:#}"))
            .show();
    }
}
