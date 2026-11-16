package org.threatlens.demo;

import android.app.Activity;
import android.os.Bundle;
import android.widget.TextView;

public final class MainActivity extends Activity {
    @Override
    public void onCreate(Bundle state) {
        super.onCreate(state);
        TextView message = new TextView(this);
        message.setText("ThreatLensDemo: static permission verification only.");
        message.setPadding(32, 32, 32, 32);
        setContentView(message);
    }
}
