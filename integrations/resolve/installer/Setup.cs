using System;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Reflection;
using System.Security.Cryptography;
using System.Windows.Forms;

[assembly: AssemblyTitle("Stage for DaVinci Resolve Setup")]
[assembly: AssemblyProduct("Stage for DaVinci Resolve")]

internal static class Setup
{
    private const string BundleName = "Stage.ofx.bundle";
    private const string Title = "Stage for DaVinci Resolve";
    private static readonly string[] Components = {
        "Contents/Win64/Stage.ofx",
        "Contents/Resources/stage-resolve-worker.exe"
    };

    [STAThread]
    private static int Main()
    {
        try
        {
            var common = Environment.GetFolderPath(Environment.SpecialFolder.CommonProgramFiles);
            if (string.IsNullOrEmpty(common))
                throw new IOException("Windows did not provide the Common Files folder.");

            Install(Path.Combine(common, "OFX", "Plugins"));
            MessageBox.Show("Stage is installed. Start or restart DaVinci Resolve Studio and clear any search "
                + "in the Edit page's Effects Library. Look for Stage under Open FX > Generators.",
                Title, MessageBoxButtons.OK, MessageBoxIcon.Information);
            return 0;
        }
        catch (Exception error)
        {
            MessageBox.Show("Setup could not install Stage. Close DaVinci Resolve Studio "
                + "before retrying.\r\n\r\n" + error.Message,
                Title, MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }

    internal static void Install(string pluginDirectory)
    {
        var root = Path.GetFullPath(pluginDirectory);
        var bundle = Path.Combine(root, BundleName);
        var transaction = Path.Combine(root, "Stage-setup-" + Guid.NewGuid().ToString("N"));
        var fresh = Path.Combine(transaction, "new");
        var previous = Path.Combine(transaction, "previous");
        var installed = false;
        Directory.CreateDirectory(fresh);

        try
        {
            using (var payload = typeof(Setup).Assembly.GetManifestResourceStream("StageBundle.zip"))
            using (var archive = new ZipArchive(payload, ZipArchiveMode.Read))
            {
                foreach (var component in Components)
                {
                    var name = BundleName + "/" + component;
                    var entry = archive.GetEntry(name) ?? archive.GetEntry(name.Replace('/', '\\'));
                    if (entry == null || entry.Length == 0)
                        throw new InvalidDataException("Setup is missing " + component + ".");

                    var file = Path.Combine(fresh, component.Replace('/', Path.DirectorySeparatorChar));
                    Directory.CreateDirectory(Path.GetDirectoryName(file));
                    entry.ExtractToFile(file);
                    using (var sha = SHA256.Create())
                    using (var source = entry.Open())
                    using (var copy = File.OpenRead(file))
                    {
                        if (!sha.ComputeHash(source).SequenceEqual(sha.ComputeHash(copy)))
                            throw new IOException("Could not verify " + component + " after copying.");
                    }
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

}
