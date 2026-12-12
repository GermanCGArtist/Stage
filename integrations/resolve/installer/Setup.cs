using System;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Text;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Threading;
using System.Windows.Forms;
using Microsoft.Win32;

[assembly: AssemblyTitle("Stage for DaVinci Resolve Setup")]
[assembly: AssemblyProduct("Stage for DaVinci Resolve")]
[assembly: AssemblyCompany("Stage")]

internal static class Setup
{
    internal const string Title = "Stage for DaVinci Resolve";
    internal const string BundleName = "Stage.ofx.bundle";
    internal const string RegistryKey = @"SOFTWARE\Stage for DaVinci Resolve";
    internal const string UninstallKey = @"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\StageForDaVinciResolve";
    internal static readonly string[] Components = {
        "Contents/Win64/Stage.ofx",
        "Contents/Resources/stage-resolve-worker.exe"
    };

    internal static string Version
    {
        get
        {
            using (var stream = Resource("Version.txt"))
            using (var reader = new StreamReader(stream))
                return reader.ReadToEnd().Trim();
        }
    }

    internal static Stream Resource(string name)
    {
        return typeof(Setup).Assembly.GetManifestResourceStream(name);
    }

    internal static bool HasEditor
    {
        get { return typeof(Setup).Assembly.GetManifestResourceNames().Contains("StageEditor.zip"); }
    }

    internal static string PluginRoot
    {
        get
        {
            var common = Environment.GetFolderPath(Environment.SpecialFolder.CommonProgramFiles);
            if (string.IsNullOrEmpty(common))
                throw new IOException("Windows did not provide the Common Files folder.");
            return Path.Combine(common, "OFX", "Plugins");
        }
    }

    internal static string EditorRoot
    {
        get { return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles), "Stage"); }
    }

    [STAThread]
    private static int Main(string[] args)
    {
        var flags = args.Select(a => a.TrimStart('/', '-').ToLowerInvariant()).ToArray();
        var silent = flags.Contains("s") || flags.Contains("silent") || flags.Contains("quiet");
        var uninstall = flags.Contains("uninstall");
        var update = flags.Contains("update");

        if (silent)
        {
            try
            {
                if (uninstall) Installer.Uninstall(null);
                else
                {
                    Installer.WaitForApplications(null, CancellationToken.None);
                    Installer.Install(!flags.Contains("pluginonly"), null);
                }
                return 0;
            }
            catch (Exception)
            {
                return 1;
            }
        }

        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);
        using (var window = new SetupWindow(uninstall ? SetupMode.Uninstall : update ? SetupMode.Update : SetupMode.Install))
        {
            Application.Run(window);
            return window.Succeeded ? 0 : 1;
        }
    }
}

internal enum SetupMode { Install, Update, Uninstall }

internal delegate void Report(int percent, string status);

internal static class Installer
{
    private static bool IsProcessAlive(Process process)
    {
        try
        {
            if (process.HasExited) return false;
            return process.Threads.Count > 0;
        }
        catch (Exception)
        {
            return false;
        }
    }

    internal static string[] RunningApplications()
    {
        var names = new System.Collections.Generic.List<string>();
        foreach (var process in Process.GetProcessesByName("Resolve"))
        {
            try
            {
                if (IsProcessAlive(process))
                {
                    names.Add("DaVinci Resolve");
                    break;
                }
            }
            finally
            {
                process.Dispose();
            }
        }
        var editor = Path.Combine(Setup.EditorRoot, "stage.exe");
        foreach (var process in Process.GetProcessesByName("stage"))
        {
            try
            {
                if (IsProcessAlive(process) &&
                    string.Equals(process.MainModule.FileName, editor, StringComparison.OrdinalIgnoreCase))
                {
                    names.Add("the Stage editor");
                    break;
                }
            }
            catch (Exception) { }
            finally
            {
                process.Dispose();
            }
        }
        return names.ToArray();
    }

    internal static void WaitForApplications(Report report, CancellationToken cancel)
    {
        while (true)
        {
            var running = RunningApplications();
            if (running.Length == 0) return;
            if (report != null)
                report(-1, "Waiting for " + string.Join(" and ", running) + " to close. Save your work and quit it to continue.");
            if (cancel.WaitHandle.WaitOne(700)) throw new OperationCanceledException();
        }
    }

    internal static void Install(bool editor, Report report)
    {
        editor = editor && Setup.HasEditor;
        Report step = report ?? (Report)delegate { };
        step(2, "Installing the Stage generator for Resolve");
        InstallPlugin(Setup.PluginRoot, (done, total) => step(2 + (int)(48 * done / Math.Max(1, total)), "Installing the Stage generator for Resolve"));

        var root = Setup.EditorRoot;
        Directory.CreateDirectory(root);
        if (editor)
        {
            step(50, "Installing the Stage editor");
            ExtractEditor(root, (done, total) => step(50 + (int)(40 * done / Math.Max(1, total)), "Installing the Stage editor"));
        }

        step(92, "Registering Stage with Windows");
        var setupCopy = Path.Combine(root, "Stage-for-Resolve-Setup.exe");
        var self = Assembly.GetExecutingAssembly().Location;
        if (!string.Equals(Path.GetFullPath(self), Path.GetFullPath(setupCopy), StringComparison.OrdinalIgnoreCase))
            File.Copy(self, setupCopy, true);

        var editorPath = Path.Combine(root, "stage.exe");
        using (var key = Registry.LocalMachine.CreateSubKey(Setup.RegistryKey))
        {
            key.SetValue("Version", Setup.Version);
            key.SetValue("InstallDir", root);
            if (File.Exists(editorPath)) key.SetValue("EditorPath", editorPath);
            key.SetValue("PluginPath", Path.Combine(Setup.PluginRoot, Setup.BundleName));
        }
        using (var key = Registry.LocalMachine.CreateSubKey(Setup.UninstallKey))
        {
            key.SetValue("DisplayName", Setup.Title);
            key.SetValue("DisplayVersion", Setup.Version);
            key.SetValue("Publisher", "Stage");
            key.SetValue("DisplayIcon", File.Exists(editorPath) ? editorPath : setupCopy);
            key.SetValue("InstallLocation", root);
            key.SetValue("UninstallString", "\"" + setupCopy + "\" /uninstall");
            key.SetValue("QuietUninstallString", "\"" + setupCopy + "\" /uninstall /S");
            key.SetValue("URLInfoAbout", "https://github.com/GermanCGArtist/Stage");
            key.SetValue("URLUpdateInfo", "https://github.com/GermanCGArtist/Stage/releases");
            key.SetValue("NoModify", 1, RegistryValueKind.DWord);
            key.SetValue("NoRepair", 1, RegistryValueKind.DWord);
            key.SetValue("EstimatedSize", (int)(DirectorySize(root) / 1024), RegistryValueKind.DWord);
        }
        if (File.Exists(editorPath))
            CreateShortcut(Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.CommonPrograms), "Stage.lnk"),
                           editorPath, "Edit Minecraft timelapses with Stage");
        step(100, "Stage is installed");
    }

    internal static void Uninstall(Report report)
    {
        Report step = report ?? (Report)delegate { };
        step(10, "Removing the Stage generator");
        var bundle = Path.Combine(Setup.PluginRoot, Setup.BundleName);
        if (Directory.Exists(bundle)) Directory.Delete(bundle, true);
        step(40, "Removing the Stage editor");
        var shortcut = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.CommonPrograms), "Stage.lnk");
        if (File.Exists(shortcut)) File.Delete(shortcut);
        var root = Setup.EditorRoot;
        var self = Path.GetFullPath(Assembly.GetExecutingAssembly().Location);
        if (Directory.Exists(root))
        {
            foreach (var file in Directory.GetFiles(root, "*", SearchOption.AllDirectories))
            {
                if (string.Equals(Path.GetFullPath(file), self, StringComparison.OrdinalIgnoreCase)) continue;
                try { File.Delete(file); } catch (IOException) { } catch (UnauthorizedAccessException) { }
            }
        }
        step(80, "Cleaning up Windows settings");
        Registry.LocalMachine.DeleteSubKeyTree(Setup.RegistryKey, false);
        Registry.LocalMachine.DeleteSubKeyTree(Setup.UninstallKey, false);
        if (Directory.Exists(root))
        {
            // The running setup copy lives in this folder, so a helper removes it after we exit.
            Process.Start(new ProcessStartInfo("cmd.exe",
                "/d /c ping 127.0.0.1 -n 3 >nul & rmdir /s /q \"" + root + "\"")
            {
                CreateNoWindow = true,
                UseShellExecute = false,
                WorkingDirectory = Path.GetTempPath(),
                WindowStyle = ProcessWindowStyle.Hidden
            });
        }
        step(100, "Stage is removed");
    }

    private static long DirectorySize(string root)
    {
        return Directory.Exists(root)
            ? Directory.GetFiles(root, "*", SearchOption.AllDirectories).Sum(f => new FileInfo(f).Length)
            : 0;
    }

    private static void CopyVerified(Stream source, string file, Action<long> progress)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(file));
        byte[] expected;
        using (var sha = SHA256.Create())
        using (var output = File.Create(file))
        {
            var buffer = new byte[1 << 20];
            int count;
            while ((count = source.Read(buffer, 0, buffer.Length)) > 0)
            {
                sha.TransformBlock(buffer, 0, count, null, 0);
                output.Write(buffer, 0, count);
                progress(count);
            }
            sha.TransformFinalBlock(buffer, 0, 0);
            expected = sha.Hash;
        }
        using (var sha = SHA256.Create())
        using (var copy = File.OpenRead(file))
        {
            if (!sha.ComputeHash(copy).SequenceEqual(expected))
                throw new IOException("Could not verify " + Path.GetFileName(file) + " after copying.");
        }
    }

    internal static void InstallPlugin(string pluginDirectory, Action<long, long> progress)
    {
        var root = Path.GetFullPath(pluginDirectory);
        Directory.CreateDirectory(root);
        var bundle = Path.Combine(root, Setup.BundleName);
        var transaction = Path.Combine(root, "Stage-setup-" + Guid.NewGuid().ToString("N"));
        var fresh = Path.Combine(transaction, "new");
        var previous = Path.Combine(transaction, "previous");
        var installed = false;
        Directory.CreateDirectory(fresh);

        try
        {
            using (var payload = Setup.Resource("StageBundle.zip"))
            using (var archive = new ZipArchive(payload, ZipArchiveMode.Read))
            {
                var entries = Setup.Components.Select(component =>
                {
                    var name = Setup.BundleName + "/" + component;
                    var entry = archive.GetEntry(name) ?? archive.GetEntry(name.Replace('/', '\\'));
                    if (entry == null || entry.Length == 0)
                        throw new InvalidDataException("Setup is missing " + component + ".");
                    return Tuple.Create(component, entry);
                }).ToArray();
                var total = entries.Sum(e => e.Item2.Length);
                long done = 0;
                foreach (var item in entries)
                {
                    var file = Path.Combine(fresh, item.Item1.Replace('/', Path.DirectorySeparatorChar));
                    using (var source = item.Item2.Open())
                        CopyVerified(source, file, count => { done += count; progress(done, total); });
                }
            }

            if (Directory.Exists(bundle))
                Directory.Move(bundle, previous);

            try
            {
                Directory.Move(fresh, bundle);
                installed = true;
            }
            catch
            {
                if (Directory.Exists(previous))
                    Directory.Move(previous, bundle);
                throw;
            }
        }
        finally
        {
            // A failed rollback leaves the older installation available in this folder.
            if (installed || !Directory.Exists(previous))
            {
                try { Directory.Delete(transaction, true); }
                catch (IOException) { }
                catch (UnauthorizedAccessException) { }
            }
        }
    }

    private static void ExtractEditor(string root, Action<long, long> progress)
    {
        using (var payload = Setup.Resource("StageEditor.zip"))
        using (var archive = new ZipArchive(payload, ZipArchiveMode.Read))
        {
            var files = archive.Entries.Where(e => !string.IsNullOrEmpty(e.Name)).ToArray();
            var total = files.Sum(e => e.Length);
            long done = 0;
            var full = Path.GetFullPath(root) + Path.DirectorySeparatorChar;
            foreach (var entry in files)
            {
                var target = Path.GetFullPath(Path.Combine(root, entry.FullName.Replace('/', Path.DirectorySeparatorChar)));
                if (!target.StartsWith(full, StringComparison.OrdinalIgnoreCase))
                    throw new InvalidDataException("Setup contains an invalid file path.");
                var staged = target + ".new";
                using (var source = entry.Open())
                    CopyVerified(source, staged, count => { done += count; progress(done, total); });
                if (File.Exists(target)) File.Delete(target);
                File.Move(staged, target);
            }
        }
    }

    private static void CreateShortcut(string path, string target, string description)
    {
        try
        {
            var shellType = Type.GetTypeFromProgID("WScript.Shell");
            var shell = Activator.CreateInstance(shellType);
            var link = shellType.InvokeMember("CreateShortcut", BindingFlags.InvokeMethod, null, shell, new object[] { path });
            var linkType = link.GetType();
            linkType.InvokeMember("TargetPath", BindingFlags.SetProperty, null, link, new object[] { target });
            linkType.InvokeMember("WorkingDirectory", BindingFlags.SetProperty, null, link, new object[] { Path.GetDirectoryName(target) });
            linkType.InvokeMember("Description", BindingFlags.SetProperty, null, link, new object[] { description });
            linkType.InvokeMember("Save", BindingFlags.InvokeMethod, null, link, null);
            Marshal.FinalReleaseComObject(link);
            Marshal.FinalReleaseComObject(shell);
        }
        catch (Exception)
        {
            // A missing Start menu entry does not affect the installation.
        }
    }

    internal static string ResolvePath()
    {
        foreach (var root in new[] { Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles) })
        {
            var path = Path.Combine(root, "Blackmagic Design", "DaVinci Resolve", "Resolve.exe");
            if (File.Exists(path)) return path;
        }
        return null;
    }
}

// --- Window -------------------------------------------------------------------------

internal static class Palette
{
    internal static readonly Color Background = Color.FromArgb(12, 14, 20);
    internal static readonly Color Surface = Color.FromArgb(22, 27, 38);
    internal static readonly Color Border = Color.FromArgb(39, 48, 67);
    internal static readonly Color Ink = Color.FromArgb(237, 241, 248);
    internal static readonly Color Dim = Color.FromArgb(168, 179, 199);
    internal static readonly Color Muted = Color.FromArgb(125, 138, 161);
    internal static readonly Color Cyan = Color.FromArgb(56, 189, 248);
    internal static readonly Color Violet = Color.FromArgb(192, 132, 252);
    internal static readonly Color Success = Color.FromArgb(34, 211, 126);
    internal static readonly Color Danger = Color.FromArgb(248, 113, 113);

    internal static GraphicsPath Rounded(RectangleF rect, float radius)
    {
        var path = new GraphicsPath();
        var d = Math.Min(radius * 2, Math.Min(rect.Width, rect.Height));
        path.AddArc(rect.X, rect.Y, d, d, 180, 90);
        path.AddArc(rect.Right - d, rect.Y, d, d, 270, 90);
        path.AddArc(rect.Right - d, rect.Bottom - d, d, d, 0, 90);
        path.AddArc(rect.X, rect.Bottom - d, d, d, 90, 90);
        path.CloseFigure();
        return path;
    }
}

internal sealed class FlatButton : Control
{
    internal bool Primary;
    private bool hover;
    private bool pressed;

    public FlatButton()
    {
        SetStyle(ControlStyles.AllPaintingInWmPaint | ControlStyles.OptimizedDoubleBuffer | ControlStyles.UserPaint
                 | ControlStyles.ResizeRedraw | ControlStyles.SupportsTransparentBackColor, true);
        Cursor = Cursors.Hand;
        BackColor = Palette.Background;
    }

    protected override void OnMouseEnter(EventArgs e) { hover = true; Invalidate(); base.OnMouseEnter(e); }
    protected override void OnMouseLeave(EventArgs e) { hover = pressed = false; Invalidate(); base.OnMouseLeave(e); }
    protected override void OnMouseDown(MouseEventArgs e) { pressed = true; Invalidate(); base.OnMouseDown(e); }
    protected override void OnMouseUp(MouseEventArgs e) { pressed = false; Invalidate(); base.OnMouseUp(e); }
    protected override void OnEnabledChanged(EventArgs e) { Invalidate(); base.OnEnabledChanged(e); }

    protected override void OnPaint(PaintEventArgs e)
    {
        var g = e.Graphics;
        g.SmoothingMode = SmoothingMode.AntiAlias;
        g.TextRenderingHint = TextRenderingHint.ClearTypeGridFit;
        g.Clear(BackColor);
        var rect = new RectangleF(0.5f, 0.5f, Width - 1.5f, Height - 1.5f);
        using (var path = Palette.Rounded(rect, 7 * DeviceDpi / 96f))
        {
            if (Primary && Enabled)
            {
                using (var brush = new LinearGradientBrush(rect, Palette.Cyan, Palette.Violet, 0f))
                    g.FillPath(brush, path);
                if (hover || pressed)
                    using (var shade = new SolidBrush(Color.FromArgb(pressed ? 60 : 30, pressed ? 0 : 255, pressed ? 0 : 255, pressed ? 0 : 255)))
                        g.FillPath(shade, path);
            }
            else
            {
                using (var fill = new SolidBrush(hover && Enabled ? Color.FromArgb(34, 41, 56) : Palette.Surface))
                    g.FillPath(fill, path);
                using (var pen = new Pen(Palette.Border))
                    g.DrawPath(pen, path);
            }
        }
        var colour = !Enabled ? Palette.Muted : Primary ? Color.FromArgb(11, 14, 23) : Palette.Ink;
        TextRenderer.DrawText(g, Text, Font, Rectangle.Round(rect), colour,
            TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter | TextFormatFlags.SingleLine);
    }
}

internal sealed class ProgressStrip : Control
{
    private int percent;
    private readonly System.Windows.Forms.Timer timer = new System.Windows.Forms.Timer { Interval = 16 };
    private readonly Stopwatch clock = Stopwatch.StartNew();
    private float shown;
    internal Color Fill = Palette.Cyan;

    public ProgressStrip()
    {
        SetStyle(ControlStyles.AllPaintingInWmPaint | ControlStyles.OptimizedDoubleBuffer | ControlStyles.UserPaint
                 | ControlStyles.ResizeRedraw, true);
        timer.Tick += delegate { Invalidate(); };
        timer.Start();
    }

    // -1 shows an animated bar for work without a known length.
    internal int Percent
    {
        get { return percent; }
        set { percent = Math.Max(-1, Math.Min(100, value)); }
    }

    protected override void Dispose(bool disposing)
    {
        if (disposing) timer.Dispose();
        base.Dispose(disposing);
    }

    protected override void OnPaint(PaintEventArgs e)
    {
        var g = e.Graphics;
        g.SmoothingMode = SmoothingMode.AntiAlias;
        g.Clear(Parent != null ? Parent.BackColor : Palette.Background);
        var track = new RectangleF(0, 0, Width - 1, Height - 1);
        var radius = Height / 2f;
        using (var path = Palette.Rounded(track, radius))
        using (var brush = new SolidBrush(Palette.Surface))
            g.FillPath(brush, path);
        var seconds = (float)clock.Elapsed.TotalSeconds;
        if (percent < 0)
        {
            var span = track.Width * 0.28f;
            var x = -span + (seconds * 0.7f % 1f) * (track.Width + span);
            g.SetClip(track);
            var bar = new RectangleF(x, 0, span, track.Height);
            using (var path = Palette.Rounded(bar, radius))
            using (var brush = new LinearGradientBrush(new RectangleF(x - 1, 0, span + 2, track.Height), Palette.Cyan, Palette.Violet, 0f))
                g.FillPath(brush, path);
            g.ResetClip();
            return;
        }
        shown += (percent / 100f - shown) * 0.15f;
        var width = Math.Max(track.Height, track.Width * shown);
        var filled = new RectangleF(0, 0, width, track.Height);
        using (var path = Palette.Rounded(filled, radius))
        using (var brush = new LinearGradientBrush(new RectangleF(-1, 0, track.Width + 2, track.Height),
                                                   Fill, Fill == Palette.Cyan ? Palette.Violet : Fill, 0f))
            g.FillPath(brush, path);
    }
}

internal sealed class SetupWindow : Form
{
    private readonly SetupMode mode;
    private readonly Image logo;
    private readonly Label heading = new Label();
    private readonly Label subheading = new Label();
    private readonly Label body = new Label();
    private readonly CheckBox editor = new CheckBox();
    private readonly ProgressStrip progress = new ProgressStrip();
    private readonly Label status = new Label();
    private readonly FlatButton primary = new FlatButton { Primary = true };
    private readonly FlatButton secondary = new FlatButton();
    private readonly CancellationTokenSource cancel = new CancellationTokenSource();
    private bool working;
    private bool finished;
    internal bool Succeeded;

    [DllImport("dwmapi.dll")]
    private static extern int DwmSetWindowAttribute(IntPtr window, int attribute, ref int value, int size);

    internal SetupWindow(SetupMode mode)
    {
        this.mode = mode;
        AutoScaleMode = AutoScaleMode.Dpi;
        AutoScaleDimensions = new SizeF(96, 96);
        Text = Setup.Title + " Setup";
        FormBorderStyle = FormBorderStyle.None;
        StartPosition = FormStartPosition.CenterScreen;
        ClientSize = new Size(560, 360);
        BackColor = Palette.Background;
        ForeColor = Palette.Ink;
        Font = new Font("Segoe UI", 10f);
        DoubleBuffered = true;
        KeyPreview = true;
        using (var stream = Setup.Resource("StageLogo.png"))
            logo = stream != null ? Image.FromStream(stream) : null;
        try { Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath); } catch (Exception) { }

        heading.SetBounds(104, 34, 420, 34);
        heading.Font = new Font("Segoe UI Semibold", 17f);
        heading.Text = mode == SetupMode.Uninstall ? "Remove Stage for Resolve" : Setup.Title;
        subheading.SetBounds(106, 70, 420, 22);
        subheading.ForeColor = Palette.Muted;
        subheading.Text = "Version " + Setup.Version + (mode == SetupMode.Update ? "  ·  Update" : "");
        body.SetBounds(32, 122, 496, 60);
        body.ForeColor = Palette.Dim;
        body.Text = mode == SetupMode.Uninstall
            ? "This removes the Stage generator from DaVinci Resolve and the Stage editor from this PC. Your projects and replays stay where they are."
            : "Adds the Stage generator to DaVinci Resolve Studio (Effects › Open FX › Generators) and the Stage editor for cameras, cuts, and looks.";
        editor.SetBounds(32, 186, 496, 26);
        editor.Text = "Also install the Stage editor (recommended)";
        editor.ForeColor = Palette.Ink;
        editor.Checked = true;
        editor.FlatStyle = FlatStyle.Flat;
        editor.FlatAppearance.BorderColor = Palette.Border;
        editor.FlatAppearance.CheckedBackColor = Palette.Cyan;
        editor.Visible = mode != SetupMode.Uninstall && Setup.HasEditor;
        progress.SetBounds(32, 238, 496, 8);
        progress.Visible = false;
        status.SetBounds(32, 254, 496, 44);
        status.ForeColor = Palette.Muted;
        primary.SetBounds(368, 304, 160, 38);
        primary.Font = new Font("Segoe UI Semibold", 10.5f);
        primary.Text = mode == SetupMode.Uninstall ? "Remove" : mode == SetupMode.Update ? "Update" : "Install";
        secondary.SetBounds(252, 304, 104, 38);
        secondary.Text = "Cancel";
        primary.Click += delegate { OnPrimary(); };
        secondary.Click += delegate { OnSecondary(); };
        Controls.AddRange(new Control[] { heading, subheading, body, editor, progress, status, primary, secondary });
        foreach (Control control in Controls)
            control.MouseDown += DragWindow;
        MouseDown += DragWindow;
        AcceptButton = null;
    }

    protected override CreateParams CreateParams
    {
        get
        {
            var parameters = base.CreateParams;
            parameters.ClassStyle |= 0x20000; // CS_DROPSHADOW
            return parameters;
        }
    }

    protected override void OnHandleCreated(EventArgs e)
    {
        base.OnHandleCreated(e);
        var round = 2;
        DwmSetWindowAttribute(Handle, 33, ref round, sizeof(int));
        var border = Palette.Border.R | (Palette.Border.G << 8) | (Palette.Border.B << 16);
        DwmSetWindowAttribute(Handle, 34, ref border, sizeof(int));
    }

    protected override void OnShown(EventArgs e)
    {
        base.OnShown(e);
        if (mode == SetupMode.Update) OnPrimary();
    }

    protected override void OnKeyDown(KeyEventArgs e)
    {
        if (e.KeyCode == Keys.Escape) OnSecondary();
        else if (e.KeyCode == Keys.Enter && primary.Enabled) OnPrimary();
        base.OnKeyDown(e);
    }

    protected override void OnFormClosing(FormClosingEventArgs e)
    {
        if (working)
        {
            cancel.Cancel();
            e.Cancel = true;
        }
        base.OnFormClosing(e);
    }

    [DllImport("user32.dll")] private static extern bool ReleaseCapture();
    [DllImport("user32.dll")] private static extern IntPtr SendMessage(IntPtr window, int message, int wparam, int lparam);

    private void DragWindow(object sender, MouseEventArgs e)
    {
        if (e.Button != MouseButtons.Left || sender is FlatButton || sender is CheckBox) return;
        ReleaseCapture();
        SendMessage(Handle, 0xA1, 2, 0); // WM_NCLBUTTONDOWN on the caption
    }

    protected override void OnPaint(PaintEventArgs e)
    {
        var g = e.Graphics;
        g.SmoothingMode = SmoothingMode.AntiAlias;
        g.InterpolationMode = InterpolationMode.HighQualityBicubic;
        var scale = DeviceDpi / 96f;
        using (var strip = new LinearGradientBrush(new Rectangle(0, 0, ClientSize.Width, 4), Palette.Cyan, Palette.Violet, 0f))
            g.FillRectangle(strip, 0, 0, ClientSize.Width, 3 * scale);
        if (logo != null) g.DrawImage(logo, 32 * scale, 32 * scale, 60 * scale, 60 * scale);
        using (var pen = new Pen(Palette.Border))
            g.DrawLine(pen, 32 * scale, 108 * scale, ClientSize.Width - 32 * scale, 108 * scale);
    }

    private void OnSecondary()
    {
        if (working) { cancel.Cancel(); secondary.Enabled = false; return; }
        Close();
    }

    private void SetStatus(int percent, string text)
    {
        if (InvokeRequired) { BeginInvoke(new Report(SetStatus), percent, text); return; }
        progress.Visible = true;
        progress.Percent = percent;
        status.Text = text;
    }

    private void OnPrimary()
    {
        if (finished)
        {
            if (primary.Text.StartsWith("Open"))
            {
                var resolve = Installer.ResolvePath();
                // Explorer starts Resolve without this setup's administrator rights.
                if (resolve != null) Process.Start("explorer.exe", "\"" + resolve + "\"");
            }
            Close();
            return;
        }
        working = true;
        primary.Enabled = false;
        editor.Enabled = false;
        secondary.Text = "Cancel";
        var withEditor = editor.Checked;
        var thread = new Thread(() =>
        {
            Exception failure = null;
            try
            {
                Installer.WaitForApplications(SetStatus, cancel.Token);
                if (mode == SetupMode.Uninstall) Installer.Uninstall(SetStatus);
                else Installer.Install(withEditor, SetStatus);
            }
            catch (Exception error)
            {
                failure = error;
            }
            BeginInvoke(new Action(() => Finish(failure)));
        });
        thread.IsBackground = true;
        thread.Start();
    }

    private void Finish(Exception failure)
    {
        working = false;
        secondary.Enabled = true;
        if (failure is OperationCanceledException)
        {
            progress.Visible = false;
            status.Text = "Nothing was changed.";
            primary.Enabled = true;
            editor.Enabled = true;
            secondary.Text = "Close";
            return;
        }
        if (failure != null)
        {
            progress.Fill = Palette.Danger;
            progress.Percent = 100;
            status.ForeColor = Palette.Danger;
            status.Text = "Setup could not finish: " + failure.Message;
            primary.Text = "Try Again";
            primary.Enabled = true;
            secondary.Text = "Close";
            return;
        }
        finished = true;
        Succeeded = true;
        progress.Fill = Palette.Success;
        progress.Percent = 100;
        status.ForeColor = Palette.Success;
        if (mode == SetupMode.Uninstall)
        {
            status.Text = "Stage for DaVinci Resolve was removed.";
            primary.Text = "Done";
        }
        else
        {
            status.Text = (mode == SetupMode.Update ? "Updated to " : "Installed ") + Setup.Version
                + ". In Resolve, find Stage under Effects › Open FX › Generators.";
            primary.Text = Installer.ResolvePath() != null ? "Open DaVinci Resolve" : "Done";
        }
        primary.Enabled = true;
        secondary.Text = "Close";
    }
}
